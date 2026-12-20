"""
Partie « défauts rares » : la classe inclusion réduite à 15 images d'entraînement.

Phase 2 : mesure de la perte, à réglages égaux, sur plusieurs tirages.
Phase 3 : baseline réglée de nouveau sur l'entraînement réduit (référence sérieuse).
Phase 4 : solutions (pondération des classes, seuil de décision tiré des coûts)
          comparées entre elles et à la référence, sur la validation, puis figées.
Phase 5 : mesure sur le test, une seule fois, des systèmes figés.
Phase 6 : analyse, sans rien changer aux choix : sensibilité aux hypothèses de coût
          (validation) et erreurs sur l'inclusion (test).
Phase 7 : CLIP et DINOv2 avec le même protocole, ajoutés après la mesure du test d'EfficientNet,
          et tableaux « aucune classe rare » contre « une classe rare ».

Toutes les évaluations se font sur la validation : le test reste réservé
à la mesure finale, une seule fois.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
import tp_utils as tp
from inspection.classification import (
    charger_modele_tronque,
    decrire,
    hog_lbp,
    predire_test_baseline,
    predire_test_dl,
    regler_ou_charger_baseline_classif,
    retirer_tete,
)
from inspection.pipeline import preparer_datasets, preparer_split
from rares.metriques import calculer_cout_total, calculer_metriques
from rares.sorties import (
    afficher_autre_modele,
    afficher_metriques,
    analyser_erreurs_test,
    ecrire_comparaison_baseline_reglee,
    ecrire_json,
    ecrire_resultats_test,
    ecrire_sensibilite,
    ecrire_solutions,
    ecrire_tableau_ecarts,
    ecrire_tableaux_et_matrices,
    figure_courbes_cout,
    figure_erreurs_inclusion,
    nom_systeme,
)


# Dossier de cache à côté de sorties/ : ne dépend pas du dossier d'où la commande est lancée
DOSSIER_CACHE = Path(config.SORTIES).parent / "cache"


##########################################################
# Réduction de la classe rare
##########################################################

def indices_reduits(
        y_train,
        classe_rare=config.RARES["classe_rare"],
        n_keep=config.RARES["effectif_rare"],
        seed=config.GRAINE,
):
    """Indices des images gardées dans l'entraînement réduit, dans leur ordre d'origine.

    Le générateur aléatoire est instancié à partir de la graine fournie : même tirage à chaque
    appel. Toutes les images des autres classes sont gardées ; n_keep images de la classe rare
    sont tirées sans remise.
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_train)

    idx_rare = np.where(y_arr == classe_rare)[0]
    idx_others = np.where(y_arr != classe_rare)[0]

    if n_keep > len(idx_rare):
        raise ValueError(
            f"Impossible de garder {n_keep} images pour la classe {classe_rare} : "
            f"elle n'en contient que {len(idx_rare)} dans l'entraînement."
        )

    idx_rare_sub = rng.choice(idx_rare, size=n_keep, replace=False)
    return np.sort(np.concatenate([idx_others, idx_rare_sub]))


def reduire_classe(
        X_train,
        y_train,
        classe_rare=config.RARES["classe_rare"],
        n_keep=config.RARES["effectif_rare"],
        seed=config.GRAINE,
):
    """Réduit le nombre d'exemples d'une classe donnée dans le jeu d'entraînement.

    Seul l'entraînement est réduit pour simuler la rareté du défaut en production.
    La validation et le test restent intacts afin de garantir une évaluation
    comparable entre les différents modèles. Le tirage est celui d'indices_reduits.

    Renvoie le couple (X_train_rare, y_train_rare) sous forme de listes Python.
    """
    idx_train_sub = indices_reduits(y_train, classe_rare, n_keep, seed)
    X_train_rare = [X_train[i] for i in idx_train_sub]
    y_train_rare = [y_train[i] for i in idx_train_sub]
    return X_train_rare, y_train_rare


def verifier_reduction(split_ref, split_reduit, seed=config.GRAINE):
    """Vérifie l'intégrité du jeu d'entraînement réduit par rapport au découpage de référence.

    split_ref correspond au résultat d'un appel indépendant à preparer_split()
    (7 éléments : X_train, y_train, X_val, y_val, X_test, y_test, classes).
    split_reduit correspond au découpage contenant l'entraînement réduit
    (6 éléments : X_train_rare, y_train_rare, X_val, y_val, X_test, y_test).
    """
    X_train_ref, y_train_ref, X_val_ref, y_val_ref, X_test_ref, y_test_ref, _ = split_ref
    X_train_red, y_train_red, X_val_red, y_val_red, X_test_red, y_test_red = split_reduit

    classe_rare = config.RARES["classe_rare"]
    n_keep = config.RARES["effectif_rare"]
    n_autres = config.NEU_N_TRAIN_PAR_CLASSE
    nb_classes_attendu = len(tp.NEU_CLASSES)

    classes, counts = np.unique(np.asarray(y_train_red), return_counts=True)
    effectifs = dict(zip(classes.tolist(), counts.tolist()))
    print("Effectifs d'entraînement après réduction :", effectifs)

    if len(effectifs) != nb_classes_attendu:
        raise RuntimeError(
            f"Nombre de classes incorrect : {len(effectifs)} trouvées, {nb_classes_attendu} attendues."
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

    if list(X_val_red) != list(X_val_ref) or list(y_val_red) != list(y_val_ref):
        raise RuntimeError("Le jeu de validation diffère du découpage de référence.")

    if list(X_test_red) != list(X_test_ref) or list(y_test_red) != list(y_test_ref):
        raise RuntimeError("Le jeu de test diffère du découpage de référence.")

    X_train_retest, y_train_retest = reduire_classe(X_train_ref, y_train_ref, seed=seed)
    if list(X_train_red) != list(X_train_retest) or list(y_train_red) != list(y_train_retest):
        raise RuntimeError("Le tirage de l'entraînement réduit n'est pas reproductible.")

    set_train_ref = set(X_train_ref)
    set_train_red = set(X_train_red)
    set_val_red = set(X_val_red)
    set_test_red = set(X_test_red)

    if not set_train_red.issubset(set_train_ref):
        raise RuntimeError("Des images de l'entraînement réduit ne viennent pas de l'entraînement complet.")

    if not set_train_red.isdisjoint(set_val_red):
        raise RuntimeError("Fuite détectée entre l'entraînement réduit et la validation.")

    if not set_train_red.isdisjoint(set_test_red):
        raise RuntimeError("Fuite détectée entre l'entraînement réduit et le test.")

    print(
        "Vérification réussie : effectifs exacts, validation/test inchangés, "
        "tirage reproductible et aucune fuite détectée."
    )


##########################################################
# Cache
##########################################################

def _parametres_cache(graines):
    """Réglages dont dépendent les résultats : un cache calculé avec d'autres valeurs est périmé."""
    return {
        "graines": list(graines),
        "classe_rare": config.RARES["classe_rare"],
        "effectif_rare": config.RARES["effectif_rare"],
    }


def _lire_cache(chemin, parametres):
    """Renvoie le contenu du cache s'il existe et correspond aux réglages actuels, sinon None."""
    if not chemin.exists():
        return None
    with open(chemin, encoding="utf-8") as f:
        donnees = json.load(f)
    if donnees.get("parametres") != parametres:
        print(f"Cache périmé (réglages de config.py modifiés), recalcul : {chemin}")
        return None
    print(f"Chargement des résultats en cache depuis : {chemin}")
    return donnees


##########################################################
# Phase 2 : perte due à la rareté, à réglages égaux
##########################################################

def evaluer_scenario(nom_scenario, ds_train, ds_val, y_train, y_val, seed=config.GRAINE):
    """Entraîne la baseline et le modèle DL à réglages égaux et évalue sur la validation."""
    resultats = {}
    predictions_val = {}

    # Pas de graine pour la baseline : elle lit les images brutes, sans augmentation,
    # et le SVM est déterministe. Son résultat ne dépend que des images d'entraînement.
    modele_baseline = regler_ou_charger_baseline_classif(
        ds_train, ds_val, y_train, y_val, regler=False
    )
    y_pred_base = predire_test_baseline(ds_val, y_val, modele_baseline)[0]
    resultats["Baseline"] = calculer_metriques(y_val, y_pred_base)
    predictions_val["Baseline"] = [int(x) for x in y_pred_base]

    # Graine indispensable : l'augmentation aléatoire a lieu à la lecture des images,
    # pendant l'extraction des embeddings du modèle de DL.
    tp.fixer_graine(seed)
    modele_dl = charger_modele_tronque(ds_train, ds_val, y_train, y_val)
    y_pred_dl = predire_test_dl(ds_val, y_val, modele_dl)[0]
    resultats["DL"] = calculer_metriques(y_val, y_pred_dl)
    predictions_val["DL"] = [int(x) for x in y_pred_dl]

    print(f"\n=== Scénario : {nom_scenario} ===")
    for methode, m in resultats.items():
        afficher_metriques(methode, m)

    return resultats, predictions_val


def calculer_complet_vs_reduit(graines, split_ref, parametres):
    """Évalue les scénarios complet et réduit sur la même série de graines, en une seule boucle."""
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    seed_ref = graines[0]

    # Second appel indépendant : la vérification compare à un découpage qui n'a pas servi à réduire
    split_controle = preparer_split()

    ds_train_complet, ds_val, _ = preparer_datasets(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    par_graine = {}
    pred_reduit_ref = None

    for seed in graines:
        print(f"\n========== Graine {seed} ==========")

        res_complet, _ = evaluer_scenario(
            f"complet (seed={seed})", ds_train_complet, ds_val, y_train, y_val, seed=seed
        )

        X_train_rare, y_train_rare = reduire_classe(X_train, y_train, seed=seed)
        split_reduit = (X_train_rare, y_train_rare, X_val, y_val, X_test, y_test)
        verifier_reduction(split_controle, split_reduit, seed=seed)

        ds_train_reduit, _, _ = preparer_datasets(
            X_train_rare, y_train_rare, X_val, y_val, X_test, y_test
        )
        res_reduit, pred_reduit = evaluer_scenario(
            f"réduit (seed={seed})", ds_train_reduit, ds_val, y_train_rare, y_val, seed=seed
        )

        par_graine[str(seed)] = {"complet": res_complet, "reduit": res_reduit}
        if seed == seed_ref:
            pred_reduit_ref = pred_reduit

    return {
        "parametres": parametres,
        "graines": list(graines),
        "par_graine": par_graine,
        "pred_reduit_ref": pred_reduit_ref,
    }


##########################################################
# Phase 3 : baseline réglée sur l'entraînement réduit
##########################################################

def regler_baseline_reduite(ds_train_reduit, ds_val, y_train_rare, y_val):
    """Règle la baseline sur l'entraînement réduit avec la grille de la partie 1 (54 configurations).

    Aucune graine : la baseline lit les images sans augmentation et le SVM est déterministe.
    Le résultat ne dépend que du tirage des 15 inclusions.
    """
    baseline = regler_ou_charger_baseline_classif(
        ds_train_reduit, ds_val, y_train_rare, y_val, regler=True
    )
    y_pred = predire_test_baseline(ds_val, y_val, baseline)[0]
    return {
        "metriques": calculer_metriques(y_val, y_pred),
        "pred": [int(x) for x in y_pred],
        "reglage": baseline["reglage"],
        "grille": baseline["grille"],
    }


def calculer_baseline_reglee(graines, split_ref, parametres):
    """Règle la baseline sur chaque tirage réduit (mêmes tirages que la phase 2)."""
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    par_graine = {}

    for seed in graines:
        print(f"\n--- Baseline réglée sur le tirage {seed} ---")
        X_rare, y_rare = reduire_classe(X_train, y_train, seed=seed)
        ds_train_reduit, ds_val, _ = preparer_datasets(
            X_rare, y_rare, X_val, y_val, X_test, y_test
        )
        par_graine[str(seed)] = regler_baseline_reduite(ds_train_reduit, ds_val, y_rare, y_val)

    return {"parametres": parametres, "par_graine": par_graine}


def lire_reglages_baseline_reduite(graines):
    """Réglages de la baseline retenus par la recherche en grille (--regler), figés dans config.py."""
    try:
        reglages = config.RARES["reglages_baseline_reduite"]
        return {str(s): dict(reglages[s]) for s in graines}
    except KeyError as erreur:
        raise KeyError(
            f"config.RARES['reglages_baseline_reduite'] manque ou n'a pas le tirage {erreur} : "
            f"y recopier les réglages retenus par la recherche en grille (lancer avec --regler)."
        ) from None


def calculer_baseline_fixee(graines, split_ref, parametres, reglages):
    """Baseline sur chaque tirage réduit, avec les réglages de config.py (sans recherche en grille).

    Même descripteurs (HOG + LBP) et même SVC que la recherche en grille, pour un seul réglage :
    on retrouve exactement la baseline réglée de la phase 3, en quelques secondes par tirage.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    par_graine = {}

    for seed in graines:
        reglage = reglages[str(seed)]
        print(f"\n--- Baseline sur le tirage {seed}, réglage de config.py : {reglage} ---")
        X_rare, y_rare = reduire_classe(X_train, y_train, seed=seed)
        ds_train_reduit, ds_val, _ = preparer_datasets(
            X_rare, y_rare, X_val, y_val, X_test, y_test
        )
        f_train, f_val = decrire(ds_train_reduit, ds_val, reglage["taille"], reglage["pixels_par_cellule"])
        svm = entrainer_baseline(f_train, y_rare, reglage)
        y_pred = decider(svm.decision_function(f_val))  # identique à svm.predict(f_val)
        par_graine[str(seed)] = {
            "metriques": calculer_metriques(y_val, y_pred),
            "pred": [int(x) for x in y_pred],
            "reglage": reglage,
            "grille": [],  # pas de recherche en grille dans ce mode
        }

    return {"parametres": parametres, "par_graine": par_graine}


def signaler_reglages_differents(reglee, reglages_config):
    """Après --regler : signale les tirages dont le réglage trouvé diffère de celui de config.py."""
    trouves = {s: r["reglage"] for s, r in reglee["par_graine"].items()}
    differents = {s: r for s, r in trouves.items() if r != reglages_config.get(s)}
    if differents:
        print("\nATTENTION : la recherche en grille ne retrouve pas les réglages de config.py pour "
              f"les tirages {sorted(differents)}. Les phases suivantes utilisent ceux qu'elle vient de "
              "trouver. Pour les figer, recopier dans config.RARES['reglages_baseline_reduite'] :")
        for s, r in trouves.items():
            print(f"    {s}: {r},")
    else:
        print("\nLa recherche en grille retrouve les réglages figés dans config.py.")


##########################################################
# Phase 4 : solutions comparées sur la validation
##########################################################

# Valeurs testées pour la règle de décision :
# - seuil sur la probabilité d'inclusion pour le DL (la régression logistique donne des probabilités) ;
# - bonus pour la baseline : le SVC n'a pas de probabilités, il fait voter 15 classifieurs
#   « une classe contre une autre ». Le bonus déplace la frontière entre l'inclusion et chacune
#   des autres classes, en faveur de l'inclusion.
SEUILS_DL = np.round(np.arange(0.01, 0.51, 0.01), 2)
BONUS_SVC = np.round(np.arange(0.0, 2.01, 0.05), 2)

# Systèmes comparés : (méthode, entraînement, règle de décision).
# Chaque solution s'applique aux deux méthodes, pour que la comparaison reste équitable.
# L'ordre va du plus simple au plus complexe : il départage les égalités de coût.
SYSTEMES = [
    ("Baseline", "simple", None),
    ("Baseline", "ponderee", None),
    ("Baseline", "simple", "bonus"),
    ("Baseline", "ponderee", "bonus"),
    ("DL", "simple", None),
    ("DL", "ponderee", None),
    ("DL", "simple", "seuil"),
    ("DL", "ponderee", "seuil"),
]


def construire_dl_tronque(k=config.INSPECTION["classifieur_k"]):
    """Même réseau que charger_modele_tronque, sans le classifieur, pour récupérer les embeddings."""
    modele = retirer_tete(tp.charger_modele("efficientnet_b0"))
    return nn.Sequential(*modele.features[:k], nn.AdaptiveAvgPool2d(1), nn.Flatten())


def calculer_representations(seed, ds_train_reduit, ds_val, reglage_baseline):
    """Embeddings DL et descripteurs HOG + LBP d'un tirage (entraînement réduit et validation).

    Même ordre que charger_modele_tronque (graine, modèle, entraînement, validation) :
    on retrouve exactement les embeddings de la phase 2.
    """
    tp.fixer_graine(seed)
    reseau = construire_dl_tronque()
    e_train = tp.extraire_embeddings(reseau, ds_train_reduit)
    e_val = tp.extraire_embeddings(reseau, ds_val)

    f_train, f_val = decrire(ds_train_reduit, ds_val,
                             reglage_baseline["taille"], reglage_baseline["pixels_par_cellule"])
    return {"e_train": e_train, "e_val": e_val, "f_train": f_train, "f_val": f_val}


def _cle_representations(reglage_baseline):
    """Réglages dont dépendent les représentations : si l'un change, le cache est périmé."""
    return np.array([
        config.RARES["classe_rare"],
        config.RARES["effectif_rare"],
        config.INSPECTION["classifieur_k"],
        reglage_baseline["taille"],
        reglage_baseline["pixels_par_cellule"],
    ])


def charger_ou_calculer_representations(graines, split_ref, reglee, recalculer):
    """Représentations de chaque tirage, mises en cache dans un fichier .npz par tirage.

    C'est la seule étape longue de la phase 4 : les solutions ne changent que le classifieur
    final, elles réutilisent toutes les mêmes embeddings et les mêmes descripteurs.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    representations = {}

    for seed in graines:
        reglage = reglee["par_graine"][str(seed)]["reglage"]
        cle = _cle_representations(reglage)
        chemin = DOSSIER_CACHE / f"rares_representations_tirage{seed}.npz"

        if chemin.exists() and not recalculer:
            donnees = np.load(chemin)
            if np.array_equal(donnees["cle"], cle):
                representations[seed] = {k: donnees[k] for k in donnees.files}
                continue
            print(f"Représentations du tirage {seed} périmées, recalcul.")

        print(f"\n--- Représentations du tirage {seed} ---")
        X_rare, y_rare = reduire_classe(X_train, y_train, seed=seed)
        ds_train_reduit, ds_val, _ = preparer_datasets(
            X_rare, y_rare, X_val, y_val, X_test, y_test
        )
        rep = calculer_representations(seed, ds_train_reduit, ds_val, reglage)
        rep["y_train"] = np.asarray(y_rare)
        rep["cle"] = cle
        np.savez(chemin, **rep)
        representations[seed] = rep

    print(f"Représentations des {len(graines)} tirages prêtes (cache : {DOSSIER_CACHE}).")
    return representations


def entrainer_dl(e_train, y_train, poids=None):
    """Classifieur de la partie 1 (régression logistique sur les embeddings), pondéré ou non."""
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=1.0, class_weight=poids))
    return clf.fit(e_train, y_train)


def entrainer_baseline(f_train, y_train, reglage, poids=None):
    """SVC avec les réglages retenus en phase 3 pour ce tirage, pondéré ou non."""
    # decision_function_shape="ovo" ne change pas predict : il donne accès aux 15 duels un contre un,
    # dont on refait le vote dans decider (le score "ovr" départage les égalités autrement que predict).
    svm = make_pipeline(StandardScaler(),
                        SVC(C=reglage["C"], gamma=reglage["gamma"], kernel="rbf", class_weight=poids,
                            decision_function_shape="ovo"))
    return svm.fit(f_train, y_train)


def calculer_scores(representations, reglee):
    """Scores de validation de chaque tirage, pour chaque méthode, pondérée ou non.

    "balanced" donne à chaque classe un poids inversement proportionnel à son effectif :
    une inclusion compte environ 4 fois plus (60 / 15) que les autres images.
    """
    nb_classes = len(tp.NEU_CLASSES)
    scores = {}

    for seed, r in representations.items():
        reglage = reglee["par_graine"][str(seed)]["reglage"]
        scores[seed] = {}
        for entrainement, poids in (("simple", None), ("ponderee", "balanced")):
            dl = entrainer_dl(r["e_train"], r["y_train"], poids)
            svm = entrainer_baseline(r["f_train"], r["y_train"], reglage, poids)

            # argmax sur les colonnes ne donne la bonne classe que si elles sont dans l'ordre 0..5
            if list(dl.classes_) != list(range(nb_classes)) or list(svm.classes_) != list(range(nb_classes)):
                raise RuntimeError("Les classes du classifieur ne sont pas dans l'ordre 0..5.")

            scores[seed][("DL", entrainement)] = dl.predict_proba(r["e_val"])
            scores[seed][("Baseline", entrainement)] = svm.decision_function(r["f_val"])

    return scores


def voter_svc(duels, bonus=0.0, classe_rare=config.RARES["classe_rare"]):
    """Refait le vote du SVC à partir de ses 15 duels « une classe contre une autre ».

    duels : decision_function en mode "ovo", une colonne par paire (i, j) avec i < j,
    dans l'ordre (0,1), (0,2), ..., (4,5) ; une valeur positive fait voter pour i.
    bonus : ajouté à chaque duel où l'inclusion est engagée, en sa faveur.
    Avec bonus = 0, on retrouve exactement predict : à égalité de votes, la classe
    de plus petit numéro l'emporte, comme dans libsvm (argmax garde le premier maximum).
    """
    nb_classes = len(tp.NEU_CLASSES)
    votes = np.zeros((len(duels), nb_classes))
    k = 0
    for i in range(nb_classes):
        for j in range(i + 1, nb_classes):
            d = duels[:, k].copy()
            if i == classe_rare:
                d += bonus
            elif j == classe_rare:
                d -= bonus
            votes[d > 0, i] += 1
            votes[d <= 0, j] += 1
            k += 1
    return votes.argmax(axis=1)


def decider(scores, seuil=None, bonus=None, classe_rare=config.RARES["classe_rare"]):
    """Décision finale à partir des scores d'un système.

    DL (probabilités, une colonne par classe) : la classe la plus probable, comme predict ;
    avec un seuil, inclusion dès que sa probabilité atteint le seuil.
    Baseline (15 duels du SVC) : le vote du SVC, comme predict ; avec un bonus, les frontières
    entre l'inclusion et les autres classes sont déplacées en faveur de l'inclusion.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.shape[1] != len(tp.NEU_CLASSES):
        return voter_svc(scores, bonus=bonus or 0.0, classe_rare=classe_rare)

    pred = scores.argmax(axis=1)
    if seuil is not None:
        pred[scores[:, classe_rare] >= seuil] = classe_rare
    return pred


def verifier_references(scores, y_val, donnees_cache, reglee):
    """Vérifie que les références recalculées depuis le cache redonnent les phases 2 et 3.

    Si ce n'est pas le cas, les représentations ne sont pas celles des phases précédentes
    et les solutions ne seraient pas comparées sur les mêmes données.
    """
    for seed in scores:
        m_dl = calculer_metriques(y_val, decider(scores[seed][("DL", "simple")]))
        pred_svm = decider(scores[seed][("Baseline", "simple")])
        m_svm = calculer_metriques(y_val, pred_svm)
        attendu_dl = donnees_cache["par_graine"][str(seed)]["reduit"]["DL"]
        attendu_svm = reglee["par_graine"][str(seed)]["metriques"]

        # La phase 3 a gardé toutes les prédictions de la baseline réglée : on les compare une à une
        nb_diff = int(np.sum(pred_svm != np.asarray(reglee["par_graine"][str(seed)]["pred"])))
        if nb_diff:
            raise RuntimeError(f"Baseline réglée, tirage {seed} : {nb_diff} prédiction(s) différente(s) "
                               f"de la phase 3.")

        for nom, obtenu, attendu in (("DL", m_dl, attendu_dl), ("Baseline réglée", m_svm, attendu_svm)):
            if (obtenu["vp"], obtenu["cout"]) != (attendu["vp"], attendu["cout"]):
                raise RuntimeError(
                    f"{nom}, tirage {seed} : {obtenu['rappel_str']} pour {obtenu['cout']:.0f} €, "
                    f"au lieu de {attendu['rappel_str']} pour {attendu['cout']:.0f} € en phase 2/3."
                )

    print("Références retrouvées à l'identique : DL et baseline réglée, sur tous les tirages.")


def choisir_parametre(valeurs, scores_par_tirage, y_val, cle, couts=None):
    """Valeur (seuil ou bonus) qui minimise le coût total cumulé sur les tirages.

    Une seule valeur pour tous les tirages : c'est elle qui sera figée.
    On minimise le coût (hypothèses de config.COUTS), pas le F1.
    En cas d'égalité, le milieu du plateau, moins sensible au hasard.
    """
    couts = np.array([
        sum(calculer_cout_total(y_val, decider(s, **{cle: v}), couts=couts) for s in scores_par_tirage)
        for v in valeurs
    ])
    meilleurs = valeurs[couts == couts.min()]
    return float(meilleurs[len(meilleurs) // 2]), couts


def evaluer_solutions(scores, y_val, graines):
    """Évalue chaque système sur chaque tirage, avec le seuil ou le bonus choisi par les coûts."""
    resultats = {}

    for methode, entrainement, regle in SYSTEMES:
        nom = nom_systeme(methode, entrainement, regle)
        scores_tirages = [scores[s][(methode, entrainement)] for s in graines]

        parametre, courbe, valeurs = None, None, None
        if regle == "seuil":
            valeurs = SEUILS_DL
        elif regle == "bonus":
            valeurs = BONUS_SVC
        if valeurs is not None:
            parametre, courbe = choisir_parametre(valeurs, scores_tirages, y_val, regle)
            # Un optimum au bord de la grille veut dire que le vrai optimum est peut-être au-delà
            if parametre in (float(valeurs[0]), float(valeurs[-1])):
                print(f"Attention : {nom}, {regle} = {parametre:g} est au bord de la grille "
                      f"[{valeurs[0]:g}, {valeurs[-1]:g}] : élargir la grille.")

        options = {regle: parametre} if regle else {}
        par_tirage = {}
        for seed, sc in zip(graines, scores_tirages):
            m = calculer_metriques(y_val, decider(sc, **options))
            m["fausses_alertes"] = m["nb_predits_rares"] - m["vp"]
            par_tirage[seed] = m

        resultats[nom] = {
            "methode": methode,
            "entrainement": entrainement,
            "regle": regle,
            "parametre": parametre,
            "valeurs": None if valeurs is None else valeurs.tolist(),
            "courbe": None if courbe is None else courbe.tolist(),
            "par_tirage": par_tirage,
        }

    return resultats


##########################################################
# Phase 5 : mesure sur le test, une seule fois, des systèmes figés
##########################################################

# Systèmes mesurés sur le test : (nom, méthode, entraînement, règle de décision).
# Les scénarios complets (60 inclusions) donnent ce que le système perd ; les solutions figées
# en phase 4 (config.RARES) donnent ce qu'elles lui font regagner.
SYSTEMES_TEST = [
    ("Baseline complète", "Baseline", "complet", None),
    ("Baseline réglée", "Baseline", "reduit", None),
    ("Baseline réglée + bonus", "Baseline", "reduit", "bonus"),
    ("DL complet", "DL", "complet", None),
    ("DL", "DL", "reduit", None),
    ("DL + seuil", "DL", "reduit", "seuil"),
]


def lire_configuration_figee():
    """Solutions figées à la phase 4, sur la validation. Elles ne changent plus après le test."""
    try:
        return {
            "DL": config.RARES["solution_dl"],
            "Baseline": config.RARES["solution_baseline"],
        }
    except KeyError as erreur:
        raise KeyError(
            f"config.RARES n'a pas la clé {erreur} : figer les solutions de la phase 4 "
            f"(solution_dl et solution_baseline) avant de mesurer le test."
        ) from None


def _reglage_partie1():
    """Réglages de la baseline de la partie 1 (scénario complet), lus dans config.INSPECTION."""
    p = config.INSPECTION
    return {"taille": p["baseline_classif_taille"], "pixels_par_cellule": p["baseline_classif_ppc"],
            "C": p["svm_C"], "gamma": p["svm_gamma"]}


def _cle_hog(reglage):
    return f"{reglage['taille']}_{reglage['pixels_par_cellule']}"


def decrire_images(ds, taille, pixels_par_cellule):
    """Descripteurs HOG + LBP de toutes les images d'un dataset (même fonction que la partie 1)."""
    return np.stack([hog_lbp(ds.image_brute(i), taille, pixels_par_cellule) for i in range(len(ds))])


def charger_ou_calculer_representations_test(graines, split_ref, reglee, recalculer):
    """Représentations nécessaires au test, en cache dans un seul fichier .npz.

    - embeddings du test : le réseau est pré-entraîné et figé, et le test n'est pas augmenté,
      donc ils sont les mêmes pour tous les tirages ;
    - embeddings de l'entraînement complet, un par graine (l'augmentation dépend de la graine),
      et de la validation, pour vérifier qu'on retrouve le scénario complet de la phase 2 ;
    - descripteurs HOG + LBP du test et de l'entraînement complet, pour chaque réglage utilisé.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    reglages = {_cle_hog(r["reglage"]): r["reglage"] for r in reglee["par_graine"].values()}
    reglages[_cle_hog(_reglage_partie1())] = _reglage_partie1()

    cle = np.array([str(config.INSPECTION["classifieur_k"])] + sorted(reglages)
                   + [str(s) for s in graines])
    chemin = DOSSIER_CACHE / "rares_representations_test.npz"

    if chemin.exists() and not recalculer:
        donnees = np.load(chemin)
        if np.array_equal(donnees["cle"], cle):
            print(f"Représentations du test chargées depuis : {chemin}")
            return {k: donnees[k] for k in donnees.files}
        print("Représentations du test périmées, recalcul.")

    print("\n--- Représentations du test et de l'entraînement complet ---")
    ds_train_complet, ds_val, ds_test = preparer_datasets(
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    rep = {"cle": cle}

    # Même ordre que charger_modele_tronque pour l'entraînement complet de chaque graine :
    # graine, modèle, entraînement, validation. On retrouve les embeddings de la phase 2.
    for seed in graines:
        tp.fixer_graine(seed)
        reseau = construire_dl_tronque()
        rep[f"e_train_complet_{seed}"] = tp.extraire_embeddings(reseau, ds_train_complet)
        rep[f"e_val_complet_{seed}"] = tp.extraire_embeddings(reseau, ds_val)

    tp.fixer_graine(graines[0])
    rep["e_test"] = tp.extraire_embeddings(construire_dl_tronque(), ds_test)

    for nom, reglage in reglages.items():
        taille, ppc = reglage["taille"], reglage["pixels_par_cellule"]
        rep[f"f_test_{nom}"] = decrire_images(ds_test, taille, ppc)
    p1 = _reglage_partie1()
    rep["f_train_complet"], rep["f_val_complet"] = decrire(
        ds_train_complet, ds_val, p1["taille"], p1["pixels_par_cellule"]
    )

    np.savez(chemin, **rep)
    print(f"Représentations du test mises en cache dans : {chemin}")
    return rep


def verifier_scenario_complet(rep_test, y_train, y_val, donnees_cache, graines):
    """Vérifie que les modèles complets recalculés redonnent la phase 2 sur la validation."""
    p1 = _reglage_partie1()
    pred_svm = decider(entrainer_baseline(rep_test["f_train_complet"], y_train, p1)
                       .decision_function(rep_test["f_val_complet"]))

    for seed in graines:
        attendu = donnees_cache["par_graine"][str(seed)]["complet"]
        pred_dl = entrainer_dl(rep_test[f"e_train_complet_{seed}"], y_train).predict(
            rep_test[f"e_val_complet_{seed}"])

        for nom, pred in (("DL complet", pred_dl), ("Baseline complète", pred_svm)):
            obtenu = calculer_metriques(y_val, pred)
            ref = attendu["DL" if nom.startswith("DL") else "Baseline"]
            if (obtenu["vp"], obtenu["cout"]) != (ref["vp"], ref["cout"]):
                raise RuntimeError(
                    f"{nom}, graine {seed} : {obtenu['rappel_str']} pour {obtenu['cout']:.0f} €, "
                    f"au lieu de {ref['rappel_str']} pour {ref['cout']:.0f} € en phase 2."
                )

    print("Scénario complet retrouvé à l'identique sur la validation, pour toutes les graines.")


def mesurer_test(representations, rep_test, reglee, y_train, y_test, graines, figee):
    """Prédictions sur le test de chaque système figé, pour chaque tirage."""
    p1 = _reglage_partie1()
    predictions = {nom: {} for nom, *_ in SYSTEMES_TEST}

    # Baseline complète : aucune part aléatoire, la même pour toutes les graines
    pred_base_complete = decider(entrainer_baseline(rep_test["f_train_complet"], y_train, p1)
                                 .decision_function(rep_test[f"f_test_{_cle_hog(p1)}"]))

    for seed in graines:
        r = representations[seed]
        reglage = reglee["par_graine"][str(seed)]["reglage"]
        f_test = rep_test[f"f_test_{_cle_hog(reglage)}"]

        for nom, methode, entrainement, regle in SYSTEMES_TEST:
            if (methode, entrainement) == ("Baseline", "complet"):
                predictions[nom][seed] = pred_base_complete
                continue

            # La pondération figée ne s'applique qu'au système avec solution
            poids = figee[methode].get("ponderation") if regle else None

            if methode == "DL":
                if entrainement == "complet":
                    clf = entrainer_dl(rep_test[f"e_train_complet_{seed}"], y_train)
                else:
                    clf = entrainer_dl(r["e_train"], r["y_train"], poids)
                scores = clf.predict_proba(rep_test["e_test"])
            else:
                svm = entrainer_baseline(r["f_train"], r["y_train"], reglage, poids)
                scores = svm.decision_function(f_test)

            options = {regle: figee[methode][regle]} if regle else {}
            predictions[nom][seed] = decider(scores, **options)

    return predictions


def controler_configuration_test(figee):
    """Signale toute modification des solutions figées après une première mesure sur le test."""
    chemin = DOSSIER_CACHE / "rares_configuration_test.json"
    actuelle = {"graines": list(config.RARES["graines"]), **figee}
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            premiere = json.load(f)
        if premiere != json.loads(json.dumps(actuelle)):
            print("\n" + "!" * 70)
            print("ATTENTION : la configuration figée a changé depuis la première mesure sur le test.")
            print(f"  Première mesure : {premiere}")
            print(f"  Maintenant      : {actuelle}")
            print("Un choix modifié après avoir vu le test rend la mesure optimiste : à justifier.")
            print("!" * 70)
    else:
        ecrire_json(chemin, actuelle)


##########################################################
# Phase 6 : analyse (sensibilité aux coûts, erreurs sur l'inclusion)
##########################################################

# Rapports testés entre le coût d'une inclusion manquée et celui d'une fausse alerte.
# Le rapport retenu dans config.COUTS (95 / 20) vaut environ 5.
RAPPORTS_COUTS = [2, 5, 10, 20]


def analyser_sensibilite(scores, y_val, graines, figee):
    """Refait le choix du seuil du DL pour d'autres hypothèses de coût, sur la validation.

    Analyse seulement : la configuration figée n'est pas modifiée. On regarde si le seuil choisi
    et la recommandation changeraient, et ce que coûterait le seuil figé si les coûts réels
    étaient différents de nos hypothèses. Renvoie une ligne par rapport de coûts testé.
    """
    base = dict(config.COUTS)
    seuil_fige = figee["DL"]["seuil"]
    entrainement = "ponderee" if figee["DL"].get("ponderation") else "simple"
    scores_tirages = [scores[s][("DL", entrainement)] for s in graines]
    nb = len(graines)

    lignes = []
    for rapport in RAPPORTS_COUTS:
        couts = {**base, "rare_mal_identifie": base["fausse_alerte_rare"] * rapport}
        seuil, courbe = choisir_parametre(SEUILS_DL, scores_tirages, y_val, "seuil", couts=couts)

        def cout_moyen(**options):
            return np.mean([calculer_cout_total(y_val, decider(s, **options), couts=couts)
                            for s in scores_tirages])

        preds = [decider(s, seuil=seuil) for s in scores_tirages]
        inclusions = [calculer_metriques(y_val, p)["vp"] for p in preds]
        alertes = [calculer_metriques(y_val, p)["nb_predits_rares"] - v for p, v in zip(preds, inclusions)]

        ligne = {
            "rapport": rapport,
            "cout_inclusion_manquee": couts["rare_mal_identifie"],
            "seuil_theorique": round(1 / (1 + rapport), 3),
            "seuil_choisi": seuil,
            "cout_sans_seuil": round(cout_moyen(), 1),
            "cout_seuil_fige": round(cout_moyen(seuil=seuil_fige), 1),
            "cout_seuil_choisi": round(float(courbe.min()) / nb, 1),
            "inclusions_seuil_choisi": ", ".join(map(str, inclusions)),
            "fausses_alertes_seuil_choisi": ", ".join(map(str, alertes)),
        }
        lignes.append(ligne)

    return lignes


def erreurs_inclusion_test(split_ref, representations, rep_test, predictions_test, seed_ref, figee):
    """Images du test mal classées autour de l'inclusion, sur le tirage de référence.

    - inclusions manquées par le DL sans seuil : celles que le seuil doit récupérer ;
    - erreurs restantes du DL avec seuil : fausses alertes et éventuelles inclusions manquées.
    Renvoie la liste des erreurs et la probabilité d'inclusion de chaque image du test,
    à comparer au seuil.
    """
    y_test = np.asarray(split_ref[5])
    noms = list(tp.NEU_CLASSES)
    idx_rare = config.RARES["classe_rare"]

    r = representations[seed_ref]
    clf = entrainer_dl(r["e_train"], r["y_train"], figee["DL"].get("ponderation"))
    p_inclusion = clf.predict_proba(rep_test["e_test"])[:, idx_rare]

    erreurs = []
    for nom in ("DL", "DL + seuil"):
        pred = predictions_test[nom][seed_ref]
        for i in np.where((y_test != pred) & ((y_test == idx_rare) | (pred == idx_rare)))[0]:
            sorte = "inclusion manquée" if y_test[i] == idx_rare else "fausse alerte"
            erreurs.append({"systeme": nom, "sorte": sorte, "index_test": int(i),
                            "vrai": noms[y_test[i]], "predit": noms[pred[i]],
                            "p_inclusion": round(float(p_inclusion[i]), 4)})
    return erreurs, p_inclusion


##########################################################
# Phase 7 : autres réseaux pré-entraînés (CLIP, DINOv2) et tableau des écarts
##########################################################

# Réseaux comparés à EfficientNet-B0, chargés par tp_utils (rien à installer en plus).
# CLIP ViT-B/32 : appris sur 400 millions de paires image-texte.
# DINOv2 ViT-S/14 : appris sans étiquettes ni texte (auto-supervisé).
AUTRES_MODELES = ("CLIP", "DINOv2")

# Grille de seuils de la phase 7 : celle de la phase 4, prolongée vers le bas (0,001 à 0,009),
# car le seuil de DINOv2 tombait au bord (0,01). La grille d'EfficientNet (phase 4) ne change pas :
# son seuil (0,04) était à l'intérieur de sa grille et a été figé avant le test.
SEUILS_AUTRES = np.round(np.concatenate([np.arange(0.001, 0.0095, 0.001), SEUILS_DL]), 3)


def charger_extracteur(nom):
    """Réseau gelé et son prétraitement d'origine. Renvoie (fonction d'encodage, prétraitement)."""
    appareil = tp.appareil()
    if nom == "CLIP":
        modele, pretraitement, _ = tp.charger_clip()
        modele = modele.to(appareil).eval()
        return modele.encode_image, pretraitement
    if nom == "DINOv2":
        modele, pretraitement = tp.charger_dino()
        return modele.to(appareil).eval(), pretraitement
    raise ValueError(f"Réseau inconnu : {nom}")


@torch.no_grad()
def extraire_embeddings_images(encoder, pretraitement, ds, taille_lot=32):
    """Embeddings de toutes les images d'un dataset, avec le prétraitement propre au réseau.

    Pas d'augmentation : chaque image a un seul embedding, le même dans tous les tirages.
    """
    appareil = tp.appareil()
    sorties = []
    for debut in range(0, len(ds), taille_lot):
        fin = min(debut + taille_lot, len(ds))
        lot = torch.stack([pretraitement(ds.image_brute(i).convert("RGB")) for i in range(debut, fin)])
        sorties.append(encoder(lot.to(appareil)).float().cpu())
    return torch.cat(sorties).numpy()


def charger_ou_calculer_embeddings(nom, split_ref, recalculer):
    """Embeddings d'entraînement (complet), de validation et de test d'un réseau, en cache.

    Sans augmentation, l'entraînement réduit d'un tirage est un simple sous-ensemble de
    l'entraînement complet : un seul calcul suffit pour les 5 tirages et les deux scénarios.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    cle = np.array([nom, str(len(X_train)), str(len(X_val)), str(len(X_test))])
    chemin = DOSSIER_CACHE / f"rares_embeddings_{nom.lower()}.npz"

    if chemin.exists() and not recalculer:
        donnees = np.load(chemin)
        if np.array_equal(donnees["cle"], cle):
            print(f"Embeddings {nom} chargés depuis : {chemin}")
            return {k: donnees[k] for k in donnees.files}

    print(f"\n--- Embeddings {nom} (entraînement, validation, test) ---")
    ds_train, ds_val, ds_test = preparer_datasets(X_train, y_train, X_val, y_val, X_test, y_test)
    encoder, pretraitement = charger_extracteur(nom)
    rep = {
        "cle": cle,
        "e_train": extraire_embeddings_images(encoder, pretraitement, ds_train),
        "e_val": extraire_embeddings_images(encoder, pretraitement, ds_val),
        "e_test": extraire_embeddings_images(encoder, pretraitement, ds_test),
    }
    np.savez(chemin, **rep)
    print(f"Embeddings {nom} (dimension {rep['e_train'].shape[1]}) mis en cache dans : {chemin}")
    return rep


def evaluer_autre_modele(emb, y_train, y_val, y_test, graines, seuil_fige):
    """Même protocole qu'EfficientNet : régression logistique sur 60 puis 15 inclusions, 5 tirages.

    Les probabilités de test ne sont calculées que si un seuil a déjà été figé dans config.py.
    """
    y_train = np.asarray(y_train)
    nb_classes = len(tp.NEU_CLASSES)
    clf_complet = entrainer_dl(emb["e_train"], y_train)
    resultats = {"complet": {}, "reduit": {}}

    for seed in graines:
        idx = indices_reduits(y_train, seed=seed)
        clf_reduit = entrainer_dl(emb["e_train"][idx], y_train[idx])
        for scenario, clf in (("complet", clf_complet), ("reduit", clf_reduit)):
            if list(clf.classes_) != list(range(nb_classes)):
                raise RuntimeError("Les classes du classifieur ne sont pas dans l'ordre 0..5.")
            resultats[scenario][seed] = {"val": clf.predict_proba(emb["e_val"])}
            if seuil_fige is not None:
                resultats[scenario][seed]["test"] = clf.predict_proba(emb["e_test"])
    return resultats


def _metriques_par_tirage(probas, y_vrai, graines, **options):
    """Métriques de chaque tirage, à partir des probabilités, avec ou sans seuil."""
    return [calculer_metriques(y_vrai, decider(probas[s], **options)) for s in graines]


def controler_seuils_autres_modeles(seuils):
    """Signale toute modification des seuils figés de CLIP et DINOv2 après leur mesure sur le test."""
    chemin = DOSSIER_CACHE / "rares_configuration_test_autres.json"
    actuelle = {"graines": list(config.RARES["graines"]), "seuils": seuils}
    if not chemin.exists():
        ecrire_json(chemin, actuelle)
        return
    with open(chemin, encoding="utf-8") as f:
        premiere = json.load(f)
    if premiere != json.loads(json.dumps(actuelle)):
        print("\n" + "!" * 70)
        print("ATTENTION : les seuils figés de CLIP/DINOv2 ont changé depuis leur première mesure sur le test.")
        print(f"  Première mesure : {premiere}")
        print(f"  Maintenant      : {actuelle}")
        print("!" * 70)


def executer_autres_modeles(dossier_sortie, split_ref, graines, donnees_cache, solutions,
                            predictions_test, recalculer):
    """Phase 7 : CLIP et DINOv2 avec le protocole d'EfficientNet, puis tableaux des écarts.

    Protocole : seuil choisi sur la validation en minimisant le coût (même grille, même règle
    qu'en phase 4), puis figé dans config.RARES["seuils_autres_modeles"] AVANT toute mesure sur
    le test. Tant qu'un seuil n'est pas figé, le test de ce réseau n'est pas mesuré.
    """
    _, y_train, _, y_val, _, y_test, _ = split_ref
    seuils_figes = dict(config.RARES.get("seuils_autres_modeles", {}))
    resultats = {}

    print("\n=== Phase 7 : CLIP et DINOv2, même protocole qu'EfficientNet (validation) ===")
    for nom in AUTRES_MODELES:
        emb = charger_ou_calculer_embeddings(nom, split_ref, recalculer)
        res = evaluer_autre_modele(emb, y_train, y_val, y_test, graines, seuils_figes.get(nom))

        probas_val = [res["reduit"][s]["val"] for s in graines]
        seuil, _ = choisir_parametre(SEUILS_AUTRES, probas_val, y_val, "seuil")
        if seuil in (float(SEUILS_AUTRES[0]), float(SEUILS_AUTRES[-1])):
            print(f"Attention : {nom}, seuil = {seuil:g} au bord de la grille : élargir la grille.")

        complet = _metriques_par_tirage({s: res["complet"][s]["val"] for s in graines}, y_val, graines)
        reduit = _metriques_par_tirage({s: res["reduit"][s]["val"] for s in graines}, y_val, graines)
        avec_seuil = _metriques_par_tirage({s: res["reduit"][s]["val"] for s in graines}, y_val, graines,
                                           seuil=seuil)
        afficher_autre_modele(nom, emb["e_train"].shape[1], complet, reduit, avec_seuil, seuil,
                              seuils_figes.get(nom))

        resultats[nom] = {"res": res, "complet_val": complet, "reduit_val": reduit, "seuil_val": avec_seuil}

    # Tableau des écarts sur la validation (baseline et EfficientNet : phases 2 et 4)
    par_graine = donnees_cache["par_graine"]
    lignes_val = [
                     ("Baseline", [par_graine[str(s)]["complet"]["Baseline"] for s in graines],
                      [solutions["Baseline simple"]["par_tirage"][s] for s in graines], "bonus",
                      [solutions["Baseline simple + bonus"]["par_tirage"][s] for s in graines]),
                     ("EfficientNet-B0", [par_graine[str(s)]["complet"]["DL"] for s in graines],
                      [solutions["DL simple"]["par_tirage"][s] for s in graines], "seuil",
                      [solutions["DL simple + seuil"]["par_tirage"][s] for s in graines]),
                 ] + [(nom, r["complet_val"], r["reduit_val"], "seuil", r["seuil_val"]) for nom, r in resultats.items()]
    ecrire_tableau_ecarts(dossier_sortie, "ecarts_classe_rare_validation.csv",
                          "Impact d'une classe rare, validation (5 tirages)", lignes_val, len(y_val))

    # Test : seulement les réseaux dont le seuil a été figé avant
    figes = [nom for nom in AUTRES_MODELES if nom in seuils_figes]
    if not figes:
        print("\nTest de CLIP et DINOv2 non mesuré : aucun seuil figé dans config.RARES['seuils_autres_modeles'].")
        return
    controler_seuils_autres_modeles({nom: seuils_figes[nom] for nom in figes})

    def depuis_predictions(nom_systeme):
        return [calculer_metriques(y_test, predictions_test[nom_systeme][s]) for s in graines]

    lignes_test = [
        ("Baseline", depuis_predictions("Baseline complète"), depuis_predictions("Baseline réglée"),
         "bonus", depuis_predictions("Baseline réglée + bonus")),
        ("EfficientNet-B0", depuis_predictions("DL complet"), depuis_predictions("DL"),
         "seuil", depuis_predictions("DL + seuil")),
    ]
    for nom in figes:
        res = resultats[nom]["res"]
        test_c = {s: res["complet"][s]["test"] for s in graines}
        test_r = {s: res["reduit"][s]["test"] for s in graines}
        lignes_test.append((nom, _metriques_par_tirage(test_c, y_test, graines),
                            _metriques_par_tirage(test_r, y_test, graines),
                            f"seuil {seuils_figes[nom]:g}",
                            _metriques_par_tirage(test_r, y_test, graines, seuil=seuils_figes[nom])))
    ecrire_tableau_ecarts(dossier_sortie, "ecarts_classe_rare_test.csv",
                          "Impact d'une classe rare, test (5 tirages, mesuré une seule fois)",
                          lignes_test, len(y_test))


##########################################################
# Point d'entrée
##########################################################

def executer(reentrainer=False, regler_baseline=False):
    """Exécute la partie « défauts rares ».

    Phase 2 : scénarios complet et réduit évalués sur la même série de graines, en une seule
    boucle. La première graine sert de référence pour le tableau comparatif et les matrices
    de confusion. Résultats en cache, recalculés avec --reentrainer.

    Phase 3 : baseline réglée sur chaque tirage réduit. Avec --regler, recherche en grille ;
    sinon, réglages figés dans config.RARES["reglages_baseline_reduite"]. Ainsi la commande
    normale relance tout, jusqu'au test, même sans cache.

    Phase 4 : solutions comparées sur la validation, à partir des représentations de chaque
    tirage (en cache, recalculées avec --reentrainer).

    Phase 5 : systèmes figés (config.RARES) mesurés sur le test, pour chaque tirage.

    Phase 6 : sensibilité aux coûts (validation) et analyse des erreurs (test), sans rien changer.

    Phase 7 : CLIP et DINOv2, seuil choisi sur la validation puis figé dans
    config.RARES["seuils_autres_modeles"] avant leur test ; tableaux des écarts.

    Renvoie un dictionnaire résumant les fichiers produits.
    """
    print("\n\n############### DETECTION DE DEFAUTS RARES (NEU-DET) #######################\n\n")
    graines = list(config.RARES["graines"])
    seed_ref = graines[0]
    parametres = _parametres_cache(graines)

    dossier_sortie = Path(config.SORTIES) / "rares"
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)

    split_ref = preparer_split()
    y_val = split_ref[3]

    # Phase 2
    chemin_cache = DOSSIER_CACHE / "rares_resultats_multi_graines.json"
    donnees_cache = None if reentrainer else _lire_cache(chemin_cache, parametres)
    if donnees_cache is None:
        donnees_cache = calculer_complet_vs_reduit(graines, split_ref, parametres)
        ecrire_json(chemin_cache, donnees_cache)

    ecrire_tableaux_et_matrices(dossier_sortie, donnees_cache, y_val, seed_ref)

    # Phase 3 : avec --regler, recherche en grille sur chaque tirage (environ 10 minutes) ;
    # sinon, réglages figés dans config.py (quelques secondes), comme la baseline de la partie 1.
    reglages_config = lire_reglages_baseline_reduite(graines)
    if regler_baseline:
        reglee = calculer_baseline_reglee(graines, split_ref, parametres)
        ecrire_json(DOSSIER_CACHE / "rares_baseline_reglee_grille.json", reglee)
        signaler_reglages_differents(reglee, reglages_config)
    else:
        chemin_fixee = DOSSIER_CACHE / "rares_baseline_reduite.json"
        parametres_fixee = {**parametres, "reglages": reglages_config}
        reglee = None if reentrainer else _lire_cache(chemin_fixee, parametres_fixee)
        if reglee is None:
            reglee = calculer_baseline_fixee(graines, split_ref, parametres_fixee, reglages_config)
            ecrire_json(chemin_fixee, reglee)

    ecrire_comparaison_baseline_reglee(dossier_sortie, donnees_cache, reglee)

    # Phase 4 : mêmes tirages, mêmes représentations ; seul le classifieur final change
    representations = charger_ou_calculer_representations(
        graines, split_ref, reglee, recalculer=reentrainer
    )
    scores = calculer_scores(representations, reglee)
    verifier_references(scores, y_val, donnees_cache, reglee)
    solutions = evaluer_solutions(scores, y_val, graines)
    choix = ecrire_solutions(dossier_sortie, solutions, graines)
    figure_courbes_cout(dossier_sortie, solutions, len(graines))

    # Phase 5 : le test, avec les solutions figées dans config.py après la phase 4
    figee = lire_configuration_figee()
    controler_configuration_test(figee)
    y_train, y_test = split_ref[1], split_ref[5]
    rep_test = charger_ou_calculer_representations_test(graines, split_ref, reglee, recalculer=reentrainer)
    verifier_scenario_complet(rep_test, y_train, y_val, donnees_cache, graines)
    predictions_test = mesurer_test(representations, rep_test, reglee, y_train, y_test, graines, figee)
    ecrire_resultats_test(dossier_sortie, predictions_test, y_test, graines, figee)

    # Phase 6 : analyse seulement, la configuration figée ne change pas
    ecrire_sensibilite(dossier_sortie, analyser_sensibilite(scores, y_val, graines, figee),
                       len(graines), figee["DL"]["seuil"])
    analyser_erreurs_test(dossier_sortie, predictions_test, y_test, graines)
    erreurs, p_inclusion = erreurs_inclusion_test(split_ref, representations, rep_test, predictions_test,
                                                  seed_ref, figee)
    figure_erreurs_inclusion(dossier_sortie, split_ref, erreurs, p_inclusion, seed_ref, figee["DL"]["seuil"])

    # Phase 7 : autres réseaux pré-entraînés, même protocole ; puis tableaux des écarts
    executer_autres_modeles(dossier_sortie, split_ref, graines, donnees_cache, solutions,
                            predictions_test, recalculer=reentrainer)

    return {
        "graines": graines,
        "synthese": str(dossier_sortie / "synthese_multi_graines.csv"),
        "baseline_reglee": str(dossier_sortie / "baseline_reglee.csv"),
        "solutions": str(dossier_sortie / "solutions_validation.csv"),
        "courbes_cout": str(dossier_sortie / "courbes_cout.png"),
        "choix_phase4": choix,
        "test": str(dossier_sortie / "test_resultats_par_tirage.csv"),
        "sensibilite": str(dossier_sortie / "sensibilite_couts.csv"),
        "erreurs_inclusion": str(dossier_sortie / "test_erreurs_inclusion.png"),
        "ecarts": str(dossier_sortie / "ecarts_classe_rare_validation.csv"),
    }


if __name__ == "__main__":
    executer()
