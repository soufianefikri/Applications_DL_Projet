"""
Partie 2 : défauts rares (NEU-DET).
------------------Déscription------------------
"""
from sympy.core.random import rng

import numpy as np
from sklearn.metrics import classification_report

import config
import tp_utils as tp
from inspection.pipeline import preparer_split, preparer_classification
from inspection.classification import charger_modele_tronque

def rapport_validation_systeme_complet():
    """
    Précision et rappel par type de défaut, SUR LA VALIDATION, du classifieur de la partie 1
    entraîné sur l'entraînement complet. Sert de point de référence avant la réduction de la classe rare.
    Le test n'est pas utilisé.
    """
    y_train, y_val, _, ds_train, ds_val, _ = preparer_classification(preparer_split())
    modele = charger_modele_tronque(ds_train, ds_val, y_train, y_val, k=config.INSPECTION["classifieur_k"])

    # prédictions sur la validation avec le classifieur entraîné
    embed_val = tp.extraire_embeddings(modele["modele"], ds_val)
    y_pred = modele["classifieur"].predict(embed_val)

    print(classification_report(np.asarray(y_val), y_pred, target_names=tp.NEU_CLASSES, digits=3))

import numpy as np
import config
import tp_utils as tp


def reduire_classe(
        X_train,
        y_train,
        classe_rare=config.RARES["classe_rare"],
        n_keep=config.RARES["effectif_rare"],
        seed=config.GRAINE,
):
    """Réduit le nombre d'exemples d'une classe donnée dans le jeu d'entraînement.

    On ne réduit volontairement que le jeu d'entraînement afin de simuler la rareté
    du défaut en production lors de l'apprentissage. Les jeux de validation et de
    test restent intacts pour garantir une évaluation fiable et comparable entre
    les différents modèles.

    Le générateur aléatoire est instancié dans la fonction à partir de la graine
    fournie pour assurer le même tirage à chaque appel, et l'ordre d'origine des
    indices est conservé afin de pouvoir réutiliser les embeddings du jeu complet.

    Renvoie le couple (X_train_rare, y_train_rare) sous forme de listes Python.
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_train)

    idx_rare = np.where(y_arr == classe_rare)[0]
    idx_others = np.where(y_arr != classe_rare)[0]

    # Contrôle explicite avant le tirage sans remise
    if n_keep > len(idx_rare):
        raise ValueError(
            f"Impossible de garder {n_keep} images pour la classe {classe_rare} : "
            f"elle n'en contient que {len(idx_rare)} dans l'entraînement."
        )

    idx_rare_sub = rng.choice(idx_rare, size=n_keep, replace=False)

    # Tri croissant pour conserver l'ordre d'origine des données
    idx_train_sub = np.sort(np.concatenate([idx_others, idx_rare_sub]))

    X_train_rare = [X_train[i] for i in idx_train_sub]
    y_train_rare = [y_train[i] for i in idx_train_sub]

    return X_train_rare, y_train_rare


def verifier_reduction(split_ref, split_reduit):
    """Vérifie l'intégrité du jeu d'entraînement réduit par rapport au découpage de référence.

    L'argument split_ref doit correspondre au résultat d'un appel indépendant à
    preparer_split(), au format à 7 éléments :
    (X_train, y_train, X_val, y_val, X_test, y_test, classes).
    Le dernier élément (classes) est ignoré lors du déballage.

    L'argument split_reduit correspond au découpage contenant l'entraînement réduit,
    au format (X_train_rare, y_train_rare, X_val, y_val, X_test, y_test).

    Cette fonction s'assure que toutes les classes de tp.NEU_CLASSES sont présentes
    avec les bons effectifs, que la validation et le test sont strictement identiques
    à la référence, que le tirage des inclusions est reproductible, et qu'il n'existe
    aucune fuite de données entre les ensembles.
    """
    X_train_ref, y_train_ref, X_val_ref, y_val_ref, X_test_ref, y_test_ref, _ = split_ref
    X_train_red, y_train_red, X_val_red, y_val_red, X_test_red, y_test_red = split_reduit

    classe_rare = config.RARES["classe_rare"]
    n_keep = config.RARES["effectif_rare"]
    n_autres = config.NEU_N_TRAIN_PAR_CLASSE
    nb_classes_attendu = len(tp.NEU_CLASSES)

    # 1. Vérification des effectifs et de la présence de toutes les classes
    classes, counts = np.unique(np.asarray(y_train_red), return_counts=True)
    effectifs = dict(zip(classes.tolist(), counts.tolist()))
    print("Effectifs d'entraînement après réduction :", effectifs)

    if len(effectifs) != nb_classes_attendu:
        raise RuntimeError(
            f"Nombre de classes incorrect dans l'entraînement réduit : "
            f"{len(effectifs)} trouvées, {nb_classes_attendu} attendues."
        )

    if effectifs.get(classe_rare) != n_keep:
        raise RuntimeError(
            f"Effectif incorrect pour la classe rare ({classe_rare}) : "
            f"attendu {n_keep}, obtenu {effectifs.get(classe_rare)}."
        )

    for c, count in effectifs.items():
        if c != classe_rare and count != n_autres:
            raise RuntimeError(
                f"Effectif incorrect pour la classe courante ({c}) : "
                f"attendu {n_autres}, obtenu {count}."
            )

    # 2. Vérification de l'intégrité de la validation et du test
    if list(X_val_red) != list(X_val_ref) or list(y_val_red) != list(y_val_ref):
        raise RuntimeError("Le jeu de validation diffère du découpage de référence.")

    if list(X_test_red) != list(X_test_ref) or list(y_test_red) != list(y_test_ref):
        raise RuntimeError("Le jeu de test diffère du découpage de référence.")

    # 3. Vérification de la reproductibilité du tirage aléatoire
    X_train_retest, y_train_retest = reduire_classe(X_train_ref, y_train_ref)
    if list(X_train_red) != list(X_train_retest) or list(y_train_red) != list(y_train_retest):
        raise RuntimeError(
            "Le tirage de l'entraînement réduit n'est pas reproductible d'un appel à l'autre."
        )

    # 4. Contrôle d'inclusion et d'absence de fuite de données via des ensembles
    set_train_ref = set(X_train_ref)
    set_train_red = set(X_train_red)
    set_val_red = set(X_val_red)
    set_test_red = set(X_test_red)

    if not set_train_red.issubset(set_train_ref):
        raise RuntimeError(
            "Certaines images de l'entraînement réduit ne proviennent pas de l'entraînement complet."
        )

    if not set_train_red.isdisjoint(set_val_red):
        raise RuntimeError(
            "Fuite de données détectée : des images sont à la fois dans l'entraînement réduit et la validation."
        )

    if not set_train_red.isdisjoint(set_test_red):
        raise RuntimeError(
            "Fuite de données détectée : des images sont à la fois dans l'entraînement réduit et le test."
        )

    print(
        "Vérification réussie : effectifs exacts, validation/test inchangés, "
        "tirage reproductible et aucune fuite détectée."
    )

def tester_reduction():
    """Débogage : charge le découpage deux fois, réduit l'entraînement et lance les vérifications."""
    # Chargement de travail, et chargement indépendant servant de référence
    split = preparer_split()
    split_ref = preparer_split()

    X_train, y_train, X_val, y_val, X_test, y_test, _ = split
    X_train_rare, y_train_rare = reduire_classe(X_train, y_train)

    split_reduit = (X_train_rare, y_train_rare, X_val, y_val, X_test, y_test)
    verifier_reduction(split_ref, split_reduit)

def executer(reentrainer: bool = False, regler_baseline: bool = False):
    """Point d'entréé appelé par run.py."""
    print("Partie défauts rares : à inmplémenter")
