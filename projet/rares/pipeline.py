"""
Partie « défauts rares » : mesure de la perte quand la classe inclusion devient rare
(phase 2), puis baseline réglée de nouveau sur l'entraînement réduit (phase 3).

Toutes les évaluations se font sur la validation : le test reste réservé
à la comparaison finale.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import config
import tp_utils as tp
from inspection.classification import (
    charger_modele_tronque,
    predire_test_baseline,
    predire_test_dl,
    regler_ou_charger_baseline_classif,
)
from inspection.pipeline import preparer_datasets, preparer_split

# Dossier de cache à côté de sorties/ : ne dépend pas du dossier d'où la commande est lancée
DOSSIER_CACHE = Path(config.SORTIES).parent / "cache"
METHODES = ("Baseline", "DL")


##########################################################
# Réduction de la classe rare
##########################################################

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
    comparable entre les différents modèles.

    Le générateur aléatoire est instancié dans la fonction à partir de la graine
    fournie pour assurer le même tirage à chaque appel, et l'ordre d'origine des
    indices est conservé.

    Renvoie le couple (X_train_rare, y_train_rare) sous forme de listes Python.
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
    idx_train_sub = np.sort(np.concatenate([idx_others, idx_rare_sub]))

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
# Coût et métriques
##########################################################

def calculer_cout_total(y_vrai, y_pred, classe_rare=config.RARES["classe_rare"]):
    """Calcule le coût total des erreurs de classification selon config.COUTS.

    Une bonne prédiction ne coûte rien. Chaque erreur est facturée selon trois cas :
    classe rare manquée, fausse alerte sur la classe rare, ou confusion entre deux
    types courants.
    """
    couts = config.COUTS
    total = 0.0

    for vrai, predit in zip(y_vrai, y_pred):
        vrai_i, predit_i = int(vrai), int(predit)
        if vrai_i == predit_i:
            continue

        if vrai_i == classe_rare:
            total += couts["rare_mal_identifie"]
        elif predit_i == classe_rare:
            total += couts["fausse_alerte_rare"]
        else:
            total += couts["confusion_courante"]

    return total


def calculer_metriques(y_vrai, y_pred, classe_rare=config.RARES["classe_rare"]):
    """Calcule le rappel, la précision, le F1 sur la classe rare, l'accuracy et le coût."""
    y_vrai_arr = np.asarray(y_vrai)
    y_pred_arr = np.asarray(y_pred)

    precision, rappel, f1, _ = precision_recall_fscore_support(
        y_vrai_arr,
        y_pred_arr,
        labels=[classe_rare],
        zero_division=0,
    )

    nb_vrais_rares = int(np.sum(y_vrai_arr == classe_rare))
    nb_predits_rares = int(np.sum(y_pred_arr == classe_rare))
    vp = int(np.sum((y_vrai_arr == classe_rare) & (y_pred_arr == classe_rare)))

    return {
        "rappel": float(rappel[0]),
        "rappel_str": f"{vp} sur {nb_vrais_rares}",
        "precision": float(precision[0]),
        "precision_str": f"{vp} sur {nb_predits_rares}",
        "vp": vp,
        "nb_vrais_rares": nb_vrais_rares,
        "nb_predits_rares": nb_predits_rares,
        "f1": float(f1[0]),
        "accuracy": float(accuracy_score(y_vrai_arr, y_pred_arr)),
        "cout": float(calculer_cout_total(y_vrai_arr, y_pred_arr, classe_rare=classe_rare)),
    }


def _afficher_metriques(nom, m):
    print(
        f"[{nom}] "
        f"Rappel inclusion: {m['rappel']:.3f} ({m['rappel_str']}) | "
        f"Précision: {m['precision']:.3f} ({m['precision_str']}) | "
        f"F1: {m['f1']:.3f} | "
        f"Accuracy: {m['accuracy']:.3f} | "
        f"Coût: {m['cout']:.0f} €"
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


def _ecrire_json(chemin, donnees):
    with open(chemin, mode="w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)
    print(f"Résultats mis en cache dans : {chemin}")


def _ecrire_csv(chemin, lignes):
    with open(chemin, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        writer.writeheader()
        writer.writerows(lignes)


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
        _afficher_metriques(methode, m)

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


def _ecrire_tableaux_et_matrices(dossier_sortie, donnees_cache, y_val, seed_ref):
    """Génère les CSV de comparaison, de synthèse multi-graines et les matrices de confusion."""
    graines = donnees_cache["graines"]
    par_graine = donnees_cache["par_graine"]
    pred_reduit_ref = donnees_cache["pred_reduit_ref"]
    metriques_cles = ["rappel", "precision", "f1", "accuracy", "cout"]

    # 1. Tableau comparatif sur la graine de référence
    res_c_ref = par_graine[str(seed_ref)]["complet"]
    res_r_ref = par_graine[str(seed_ref)]["reduit"]

    lignes = []
    for methode in METHODES:
        ligne = {"methode": methode, "seed": seed_ref}
        for cle in metriques_cles:
            val_c = res_c_ref[methode][cle]
            val_r = res_r_ref[methode][cle]
            ligne[f"{cle}_complet"] = round(val_c, 4)
            ligne[f"{cle}_reduit"] = round(val_r, 4)
            ligne[f"{cle}_ecart"] = round(val_r - val_c, 4)
        ligne["rappel_inclusion_detail_complet"] = res_c_ref[methode]["rappel_str"]
        ligne["rappel_inclusion_detail_reduit"] = res_r_ref[methode]["rappel_str"]
        ligne["precision_inclusion_detail_complet"] = res_c_ref[methode]["precision_str"]
        ligne["precision_inclusion_detail_reduit"] = res_r_ref[methode]["precision_str"]
        lignes.append(ligne)

    chemin_csv = dossier_sortie / "comparaison_complet_vs_reduit.csv"
    _ecrire_csv(chemin_csv, lignes)
    print(f"\nTableau comparatif (seed={seed_ref}) écrit dans : {chemin_csv}")

    # 2. Résultats détaillés par graine
    lignes_detail = []
    for seed in graines:
        for scenario in ("complet", "reduit"):
            for methode in METHODES:
                m = par_graine[str(seed)][scenario][methode]
                lignes_detail.append({
                    "seed": seed,
                    "scenario": scenario,
                    "methode": methode,
                    "rappel": round(m["rappel"], 4),
                    "rappel_str": m["rappel_str"],
                    "precision": round(m["precision"], 4),
                    "precision_str": m["precision_str"],
                    "f1": round(m["f1"], 4),
                    "accuracy": round(m["accuracy"], 4),
                    "cout": round(m["cout"], 4),
                })

    chemin_detail = dossier_sortie / "resultats_par_graine.csv"
    _ecrire_csv(chemin_detail, lignes_detail)

    # 3. Synthèse multi-graines : étendues (min à max) et valeurs de chaque graine
    print("\n=== Synthèse multi-graines (étendues min à max) ===")
    lignes_resume = []
    for methode in METHODES:
        ligne = {"methode": methode}
        print(f"\n[{methode}]")

        for scenario in ("complet", "reduit"):
            vps = [par_graine[str(s)][scenario][methode]["vp"] for s in graines]
            total_rares = par_graine[str(graines[0])][scenario][methode]["nb_vrais_rares"]
            etendue_img = (
                f"{min(vps)} sur {total_rares}"
                if min(vps) == max(vps)
                else f"{min(vps)} à {max(vps)} sur {total_rares}"
            )
            valeurs = ", ".join(str(v) for v in vps)
            ligne[f"rappel_images_{scenario}"] = etendue_img
            ligne[f"rappel_images_{scenario}_par_graine"] = valeurs
            print(f"  inclusions détectées ({scenario:7s}) : {etendue_img}  ({valeurs})")

        for cle in metriques_cles:
            vals_c = [par_graine[str(s)]["complet"][methode][cle] for s in graines]
            vals_r = [par_graine[str(s)]["reduit"][methode][cle] for s in graines]
            min_c, max_c = min(vals_c), max(vals_c)
            min_r, max_r = min(vals_r), max(vals_r)

            ligne[f"{cle}_complet_min"] = round(min_c, 4)
            ligne[f"{cle}_complet_max"] = round(max_c, 4)
            ligne[f"{cle}_reduit_min"] = round(min_r, 4)
            ligne[f"{cle}_reduit_max"] = round(max_r, 4)

            if cle == "cout":
                print(f"  {cle:10s} : complet=[{min_c:.0f} à {max_c:.0f} €] | "
                      f"réduit=[{min_r:.0f} à {max_r:.0f} €]")
            else:
                print(f"  {cle:10s} : complet=[{min_c:.3f} à {max_c:.3f}] | "
                      f"réduit=[{min_r:.3f} à {max_r:.3f}]")
        lignes_resume.append(ligne)

    chemin_resume = dossier_sortie / "synthese_multi_graines.csv"
    _ecrire_csv(chemin_resume, lignes_resume)
    print(f"\nFichiers écrits : {chemin_detail} et {chemin_resume}")

    # 4. Matrices de confusion des modèles réduits sur la graine de référence
    noms_classes = list(tp.NEU_CLASSES)
    idx_rare = config.RARES["classe_rare"]
    nom_rare = noms_classes[idx_rare]

    for methode, y_pred in pred_reduit_ref.items():
        cm = confusion_matrix(y_val, y_pred, labels=range(len(noms_classes)))
        chemin_cm = dossier_sortie / f"matrice_confusion_reduit_{methode.lower()}.csv"

        with open(chemin_cm, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["vrai\\predit"] + noms_classes)
            for nom, row in zip(noms_classes, cm):
                writer.writerow([nom] + row.tolist())

        print(f"\n--- Matrice de confusion ({methode}, réduit, seed={seed_ref}, validation) ---")
        print(cm)

        detail_ligne = {nom: int(nb) for nom, nb in zip(noms_classes, cm[idx_rare])}
        print(f"Répartition des vraies '{nom_rare}' prédites : {detail_ligne}")
        print(f"Sauvegardée dans : {chemin_cm}")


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


def ecrire_comparaison_baseline_reglee(dossier_sortie, donnees_cache, reglee):
    """Compare, tirage par tirage, la baseline figée, la baseline réglée et le DL (scénario réduit)."""
    par_graine = donnees_cache["par_graine"]
    lignes, lignes_grille = [], []

    print("\n=== Scénario réduit : baseline figée, baseline réglée et DL ===")
    for seed in donnees_cache["graines"]:
        figee = par_graine[str(seed)]["reduit"]["Baseline"]
        dl = par_graine[str(seed)]["reduit"]["DL"]
        r = reglee["par_graine"][str(seed)]
        m = r["metriques"]

        lignes.append({
            "seed": seed,
            "inclusions_figee": figee["vp"],
            "inclusions_reglee": m["vp"],
            "inclusions_dl": dl["vp"],
            "accuracy_figee": round(figee["accuracy"], 4),
            "accuracy_reglee": round(m["accuracy"], 4),
            "cout_figee": figee["cout"],
            "cout_reglee": m["cout"],
            "cout_dl": dl["cout"],
            **{f"reglage_{k}": v for k, v in r["reglage"].items()},
        })
        lignes_grille += [{"seed": seed, **ligne} for ligne in r["grille"]]

        print(f"  tirage {seed} : figée {figee['rappel_str']} ({figee['accuracy']:.3f}) | "
              f"réglée {m['rappel_str']} ({m['accuracy']:.3f}) | "
              f"DL {dl['rappel_str']} | réglage retenu {r['reglage']}")

    _ecrire_csv(dossier_sortie / "baseline_reglee.csv", lignes)
    _ecrire_csv(dossier_sortie / "baseline_reglee_grilles.csv", lignes_grille)
    print(f"Fichiers écrits dans : {dossier_sortie}")


##########################################################
# Point d'entrée
##########################################################

def executer(reentrainer=False, regler_baseline=False):
    """Exécute la partie « défauts rares ».

    Phase 2 : scénarios complet et réduit évalués sur la même série de graines, en une seule
    boucle. La première graine sert de référence pour le tableau comparatif et les matrices
    de confusion. Résultats en cache, recalculés avec --reentrainer.

    Phase 3 : baseline réglée sur chaque tirage réduit. Recalculée avec --regler, sinon relue
    depuis le cache s'il existe.

    Renvoie un dictionnaire résumant les fichiers produits.
    """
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
        _ecrire_json(chemin_cache, donnees_cache)

    _ecrire_tableaux_et_matrices(dossier_sortie, donnees_cache, y_val, seed_ref)

    # Phase 3 : --regler refait la recherche en grille, sinon on relit le cache s'il existe
    chemin_reglee = DOSSIER_CACHE / "rares_baseline_reglee.json"
    reglee = None if regler_baseline else _lire_cache(chemin_reglee, parametres)
    if reglee is None and regler_baseline:
        reglee = calculer_baseline_reglee(graines, split_ref, parametres)
        _ecrire_json(chemin_reglee, reglee)

    if reglee is not None:
        ecrire_comparaison_baseline_reglee(dossier_sortie, donnees_cache, reglee)
    else:
        print("\nBaseline réglée sur le jeu réduit : pas encore calculée (lancer avec --regler).")

    return {
        "graines": graines,
        "synthese": str(dossier_sortie / "synthese_multi_graines.csv"),
        "baseline_reglee": str(dossier_sortie / "baseline_reglee.csv") if reglee is not None else None,
    }


if __name__ == "__main__":
    executer()
