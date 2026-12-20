"""
Sorties de la partie « défauts rares » : tableaux .csv, figures .png et résumés dans le terminal.
Les fonctions ici ne font que restituer les résultats calculés par rares/pipeline.py
dans le dossier `projet/sorties/rares/` ; elles ne changent aucun choix.
"""
import csv
import json
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # figures écrites sur le disque (.png), sans fenêtre
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

import config
import tp_utils as tp
from inspection.pipeline import preparer_datasets
from inspection.sorties import matrice_confusion_classif, produire_matrices_classif, sauver_figure
from rares.metriques import calculer_metriques, decomposer_erreurs, intervalle_wilson


METHODES = ("Baseline", "DL")


##########################################################
# Utilitaires d'écriture
##########################################################

def ecrire_csv(chemin, lignes):
    with open(chemin, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        writer.writeheader()
        writer.writerows(lignes)


def ecrire_json(chemin, donnees):
    with open(chemin, mode="w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)
    print(f"Résultats mis en cache dans : {chemin}")


def afficher_metriques(nom, m):
    print(
        f"[{nom}] "
        f"Rappel inclusion: {m['rappel']:.3f} ({m['rappel_str']}) | "
        f"Précision: {m['precision']:.3f} ({m['precision_str']}) | "
        f"F1: {m['f1']:.3f} | "
        f"Accuracy: {m['accuracy']:.3f} | "
        f"Coût: {m['cout']:.0f} €"
    )


##########################################################
# Phase 2 : complet contre réduit
##########################################################

def ecrire_tableaux_et_matrices(dossier_sortie, donnees_cache, y_val, seed_ref):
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
    ecrire_csv(chemin_csv, lignes)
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
    ecrire_csv(chemin_detail, lignes_detail)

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
    ecrire_csv(chemin_resume, lignes_resume)
    print(f"\nFichiers écrits : {chemin_detail} et {chemin_resume}")

    # 4. Matrices de confusion des modèles réduits sur la graine de référence
    print(f"\n--- Matrices de confusion (Baseline et DL réduits, seed={seed_ref}, validation) ---")
    # Figures côte à côte Baseline / DL : cases en rappels normalisés, puis en nombres d'images
    titres = (f"Baseline réduit, seed={seed_ref}", f"DL réduit, seed={seed_ref}")
    for normaliser, nom_fichier in ((True, "matrices_confusion_reduit.png"),
                                    (False, "matrice_confusion_reduit_effectifs.png")):
        produire_matrices_classif(
            pred_reduit_ref["Baseline"],
            pred_reduit_ref["DL"],
            y_val,
            chemin=dossier_sortie / nom_fichier,
            titres=titres,
            normaliser=normaliser,
        )


##########################################################
# Phase 3 : baseline réglée
##########################################################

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

    ecrire_csv(dossier_sortie / "baseline_reglee.csv", lignes)
    if lignes_grille:  # seulement après une recherche en grille (--regler)
        ecrire_csv(dossier_sortie / "baseline_reglee_grilles.csv", lignes_grille)
    print(f"Fichiers écrits dans : {dossier_sortie}")


##########################################################
# Phase 4 : solutions comparées sur la validation
##########################################################

def nom_systeme(methode, entrainement, regle):
    nom = f"{methode} {entrainement}"
    return f"{nom} + {regle}" if regle else nom


def ecrire_solutions(dossier_sortie, solutions, graines):
    """Tableau de comparaison, courbes coût / seuil et système retenu."""
    couts = config.COUTS
    seuil_theorique = couts["fausse_alerte_rare"] / (couts["fausse_alerte_rare"] + couts["rare_mal_identifie"])

    print("\n=== Phase 4 : solutions comparées sur la validation (5 tirages) ===")
    print(f"Seuil théorique si les probabilités étaient fiables : "
          f"{couts['fausse_alerte_rare']} / ({couts['fausse_alerte_rare']} + "
          f"{couts['rare_mal_identifie']}) = {seuil_theorique:.2f}")

    lignes, lignes_courbes = [], []
    for nom, res in solutions.items():
        pt = [res["par_tirage"][s] for s in graines]
        inclusions = [m["vp"] for m in pt]
        alertes = [m["fausses_alertes"] for m in pt]
        couts_tirages = [m["cout"] for m in pt]
        res["cout_moyen"] = float(np.mean(couts_tirages))

        # Comparaison tirage par tirage avec la référence de la même méthode
        ref = solutions[nom_systeme(res["methode"], "simple", None)]
        gains = [ref["par_tirage"][s]["cout"] - res["par_tirage"][s]["cout"] for s in graines]
        res["tirages_gagnes"] = sum(g > 0 for g in gains)
        res["tirages_perdus"] = sum(g < 0 for g in gains)

        parametre = "" if res["parametre"] is None else f" ({res['regle']} = {res['parametre']:g})"
        print(f"\n[{nom}]{parametre}")
        print(f"  inclusions reconnues : {', '.join(map(str, inclusions))} sur {pt[0]['nb_vrais_rares']}")
        print(f"  fausses alertes      : {', '.join(map(str, alertes))}")
        print(f"  coût                 : {', '.join(f'{c:.0f}' for c in couts_tirages)} € "
              f"(moyenne {res['cout_moyen']:.0f} €)")
        if res["regle"] or res["entrainement"] != "simple":
            print(f"  par rapport à {res['methode']} simple : moins cher sur {res['tirages_gagnes']} "
                  f"tirage(s), plus cher sur {res['tirages_perdus']}")

        for seed, m in zip(graines, pt):
            lignes.append({
                "systeme": nom,
                "seed": seed,
                "parametre": res["parametre"],
                "inclusions": m["vp"],
                "nb_inclusions": m["nb_vrais_rares"],
                "fausses_alertes": m["fausses_alertes"],
                "accuracy": round(m["accuracy"], 4),
                "cout": m["cout"],
            })
        if res["courbe"] is not None:
            lignes_courbes += [{"systeme": nom, res["regle"]: v, "cout_total_5_tirages": c}
                               for v, c in zip(res["valeurs"], res["courbe"])]

    ecrire_csv(dossier_sortie / "solutions_validation.csv", lignes)
    for regle in ("seuil", "bonus"):
        courbes = [l for l in lignes_courbes if regle in l]
        if courbes:
            ecrire_csv(dossier_sortie / f"courbe_cout_{regle}.csv", courbes)

    # Système au coût moyen le plus bas ; à égalité, le premier de SYSTEMES (le plus simple)
    retenu = min(solutions, key=lambda n: solutions[n]["cout_moyen"])
    res = solutions[retenu]
    choix = {
        "systeme": retenu,
        "methode": res["methode"],
        "ponderation": "balanced" if res["entrainement"] == "ponderee" else None,
        "regle": res["regle"],
        "parametre": res["parametre"],
        "cout_moyen_validation": res["cout_moyen"],
    }
    with open(dossier_sortie / "choix_phase4.json", mode="w", encoding="utf-8") as f:
        json.dump(choix, f, indent=2, ensure_ascii=False)

    print(f"\nSystème au coût moyen le plus bas : {retenu} ({res['cout_moyen']:.0f} € en moyenne).")
    print("À vérifier tirage par tirage avant de le figer dans config.RARES (phase 5).")
    print(f"Fichiers écrits dans : {dossier_sortie}")
    return choix


### Courbes coût / seuil et coût / bonus ###

# Une couleur par entraînement (mêmes couleurs dans les deux graphiques) ; le pointillé
# laisse voir la courbe « simple » quand les deux se superposent.
STYLE_ENTRAINEMENT = {
    "simple": {"color": "#257de0", "linestyle": "-", "label": "simple"},
    "ponderee": {"color": "#f47230", "linestyle": "--", "label": "pondérée"},
}
GRIS_REFERENCE = "#666666"


def tracer_courbes_cout(ax, solutions, methode, regle, nb_tirages, valeur_figee=None, echelle_log=False):
    """Coût moyen par tirage (validation) en fonction du seuil ou du bonus, pour les systèmes
    d'une méthode qui utilisent cette règle (simple et pondérée).

    - point : valeur retenue par la phase 4 (coût minimal, milieu du plateau en cas d'égalité) ;
    - ligne horizontale pointillée : la même méthode sans règle de décision ni pondération ;
    - ligne verticale tiretée : valeur figée dans config.RARES, si elle existe.
    """
    for res in solutions.values():
        if res["methode"] != methode or res["regle"] != regle:
            continue
        style = STYLE_ENTRAINEMENT[res["entrainement"]]
        valeurs = np.asarray(res["valeurs"])
        couts = np.asarray(res["courbe"]) / nb_tirages
        ax.plot(valeurs, couts, color=style["color"], linestyle=style["linestyle"], linewidth=2,
                label=f"{methode} {style['label']}")

        # Valeur retenue : un point cerclé de blanc pour rester lisible sur la courbe
        i = int(np.argmin(np.abs(valeurs - res["parametre"])))
        ax.plot(valeurs[i], couts[i], "o", markersize=8, color=style["color"],
                markeredgecolor="white", markeredgewidth=2, zorder=3,
                label=f"retenu ({style['label']}) : {regle} {res['parametre']:g}, {couts[i]:.0f} €")

    sans_regle = solutions[nom_systeme(methode, "simple", None)]
    cout_sans_regle = np.mean([m["cout"] for m in sans_regle["par_tirage"].values()])
    ax.axhline(cout_sans_regle, color=GRIS_REFERENCE, linestyle=":", linewidth=1.5,
               label=f"{methode} simple sans {regle} : {cout_sans_regle:.0f} €")

    if valeur_figee is not None:
        ax.axvline(valeur_figee, color=GRIS_REFERENCE, linestyle="--", linewidth=1,
                   label=f"figé dans config.py : {valeur_figee:g}")

    if echelle_log:
        ax.set_xscale("log")
        testees = _valeurs_testees(solutions, methode, regle)
        graduations = [v for v in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
                       if min(testees) <= v <= max(testees)]
        ax.set_xticks(graduations)
        ax.set_xticklabels([f"{v:g}" for v in graduations])
        ax.minorticks_off()

    ax.set_xlabel(f"{regle} (échelle logarithmique)" if echelle_log else regle)
    ax.set_ylabel(f"coût moyen par tirage (€, validation, {nb_tirages} tirages)")
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for bord in ("top", "right"):
        ax.spines[bord].set_visible(False)
    ax.legend(fontsize=8, frameon=False)


def _valeurs_testees(solutions, methode, regle):
    """Toutes les valeurs testées (seuils ou bonus) pour une méthode et une règle."""
    return [v for res in solutions.values()
            if res["methode"] == methode and res["regle"] == regle for v in res["valeurs"]]


def figure_courbes_cout(dossier_sortie, solutions, nb_tirages):
    """Figure courbes_cout.png en deux cases : coût / seuil des systèmes DL, coût / bonus des baselines.

    Mêmes données que courbe_cout_seuil.csv et courbe_cout_bonus.csv, ramenées à un coût moyen
    par tirage pour être comparables à solutions_validation.csv. Renvoie le chemin du fichier écrit.
    """
    figee_dl = config.RARES.get("solution_dl", {})
    figee_baseline = config.RARES.get("solution_baseline", {})

    fig, (ax_dl, ax_base) = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    tracer_courbes_cout(ax_dl, solutions, "DL", "seuil", nb_tirages,
                        valeur_figee=figee_dl.get("seuil"), echelle_log=True)
    ax_dl.set_title("DL (EfficientNet-B0) : coût selon le seuil sur p(inclusion)")
    tracer_courbes_cout(ax_base, solutions, "Baseline", "bonus", nb_tirages,
                        valeur_figee=figee_baseline.get("bonus"))
    ax_base.set_title("Baseline (HOG + LBP + SVM) : coût selon le bonus donné à l'inclusion")
    fig.suptitle("Choix de la règle de décision par le coût (validation, entraînement réduit à "
                 f"{config.RARES['effectif_rare']} inclusions)")

    return sauver_figure(fig, Path(dossier_sortie) / "courbes_cout.png")


##########################################################
# Phase 5 : test
##########################################################

def ecrire_resultats_test(dossier_sortie, predictions, y_test, graines, figee):
    """Résultats du test : tirage par tirage, type par type avec intervalle, erreurs sur l'inclusion."""
    y_test = np.asarray(y_test)
    noms_classes = list(tp.NEU_CLASSES)
    idx_rare = config.RARES["classe_rare"]
    seed_ref = graines[0]
    n_images = len(y_test)

    print(f"\n=== Phase 5 : test ({n_images} images, {int(np.sum(y_test == idx_rare))} inclusions), "
          f"mesuré une seule fois ===")
    print(f"Solutions figées en phase 4 : DL {figee['DL']} | Baseline {figee['Baseline']}")

    # 1. Tirage par tirage : inclusions, fausses alertes, coût pour 100 tôles
    lignes = []
    for nom in predictions:  # dans l'ordre de SYSTEMES_TEST
        ms = []
        for seed in graines:
            m = calculer_metriques(y_test, predictions[nom][seed])
            m["fausses_alertes"] = m["nb_predits_rares"] - m["vp"]
            m["cout_100"] = m["cout"] * 100 / n_images
            ms.append(m)
            lignes.append({
                "systeme": nom, "seed": seed,
                "inclusions": m["vp"], "nb_inclusions": m["nb_vrais_rares"],
                "fausses_alertes": m["fausses_alertes"],
                "accuracy": round(m["accuracy"], 4),
                "cout_total": m["cout"], "cout_pour_100_toles": round(m["cout_100"], 1),
            })

        inclusions = ", ".join(str(m["vp"]) for m in ms)
        alertes = ", ".join(str(m["fausses_alertes"]) for m in ms)
        accuracies = ", ".join(format(m["accuracy"], ".3f") for m in ms)
        couts_100 = ", ".join(format(m["cout_100"], ".0f") for m in ms)
        print(f"\n[{nom}]")
        print(f"  inclusions reconnues : {inclusions} sur {ms[0]['nb_vrais_rares']}")
        print(f"  fausses alertes      : {alertes}")
        print(f"  accuracy             : {accuracies}")
        print(f"  coût pour 100 tôles  : {couts_100} € "
              f"(moyenne {np.mean([m['cout_100'] for m in ms]):.0f} €)")

    ecrire_csv(dossier_sortie / "test_resultats_par_tirage.csv", lignes)

    # 2. Type par type, sur le tirage de référence, avec intervalle de Wilson à 95 % (CSV seulement),
    #    et matrice de confusion de chaque système (PNG)
    print(f"\n--- Matrices de confusion (diagonale = rappel type par type) (test, tirage {seed_ref}) ---")
    lignes_types = []
    for nom in predictions:
        cm = confusion_matrix(y_test, predictions[nom][seed_ref], labels=range(len(noms_classes)))
        for k, classe in enumerate(noms_classes):
            n, vp = int(cm[k].sum()), int(cm[k, k])
            bas, haut = intervalle_wilson(vp, n)
            lignes_types.append({"systeme": nom, "seed": seed_ref, "type": classe, "reconnues": vp,
                                 "total": n, "rappel": round(vp / n, 4),
                                 "ic95_bas": round(bas, 4), "ic95_haut": round(haut, 4)})

        # Matrice de confusion
        # Nom de fichier sans accent ni espace : « Baseline réglée + bonus » -> baseline_reglee_plus_bonus
        slug = unicodedata.normalize("NFKD", nom.lower()).encode("ascii", "ignore").decode()
        slug = slug.replace("+", "plus").replace(" ", "_").replace("__", "_")
        fig = matrice_confusion_classif(predictions[nom][seed_ref], y_test, nom)
        # Titre sur deux lignes et recadrage : la figure seule (sans ax fourni) n'est pas recadrée
        fig.axes[0].set_title(f"Matrice de confusion : {nom}\n"
                              f"test, tirage {seed_ref}, normalisée par ligne (rappel)")
        fig.tight_layout()
        sauver_figure(fig, dossier_sortie / f"test_confusion_{slug}.png")

    chemin_rappels = dossier_sortie / "test_rappel_par_type.csv"
    ecrire_csv(chemin_rappels, lignes_types)
    print(f"\nRappel type par type avec intervalle de confiance à 95 % : {chemin_rappels}")


##########################################################
# Phase 6 : analyse
##########################################################

def ecrire_sensibilite(dossier_sortie, lignes, nb_tirages, seuil_fige):
    """Affiche et écrit dans sensibilite_couts.csv la sensibilité du seuil du DL aux coûts supposés."""
    print(f"\n=== Phase 6 : sensibilité aux hypothèses de coût (validation, {nb_tirages} tirages) ===")
    print(f"Fausse alerte fixée à {config.COUTS['fausse_alerte_rare']} € ; on fait varier le coût d'une "
          f"inclusion manquée. Coûts moyens par tirage.")
    for ligne in lignes:
        print(f"  rapport {ligne['rapport']:2d} (oubli {ligne['cout_inclusion_manquee']:3d} €) : seuil théorique "
              f"{ligne['seuil_theorique']:.2f}, seuil choisi {ligne['seuil_choisi']:.2f} | coût sans seuil "
              f"{ligne['cout_sans_seuil']:.0f} €, seuil figé {seuil_fige:g} : {ligne['cout_seuil_fige']:.0f} €, "
              f"seuil choisi : {ligne['cout_seuil_choisi']:.0f} € | inclusions {ligne['inclusions_seuil_choisi']}, "
              f"fausses alertes {ligne['fausses_alertes_seuil_choisi']}")

    ecrire_csv(dossier_sortie / "sensibilite_couts.csv", lignes)


def analyser_erreurs_test(dossier_sortie, predictions_test, y_test, graines):
    """Décompose le coût de chaque système sur le test : combien d'erreurs de chaque sorte, à quel coût."""
    couts = config.COUTS
    prix = {"inclusions_manquees": couts["rare_mal_identifie"],
            "fausses_alertes": couts["fausse_alerte_rare"],
            "confusions_courantes": couts["confusion_courante"]}

    print("\n=== Phase 6 : d'où vient le coût sur le test (étendue sur les tirages) ===")
    lignes = []
    for nom in predictions_test:  # dans l'ordre de SYSTEMES_TEST
        par_tirage = [decomposer_erreurs(y_test, predictions_test[nom][s]) for s in graines]
        morceaux = []
        for sorte, cout_unitaire in prix.items():
            valeurs = [d[sorte] for d in par_tirage]
            etendue = f"{min(valeurs)}" if min(valeurs) == max(valeurs) else f"{min(valeurs)} à {max(valeurs)}"
            libelle = {"inclusions_manquees": "inclusions manquées", "fausses_alertes": "fausses alertes",
                       "confusions_courantes": "confusions courantes"}[sorte]
            morceaux.append(f"{libelle} {etendue} (× {cout_unitaire} €)")
        print(f"  {nom:24s} : " + " | ".join(morceaux))
        lignes += [{"systeme": nom, "seed": s, **d,
                    **{f"cout_{sorte}": d[sorte] * c for sorte, c in prix.items()}}
                   for s, d in zip(graines, par_tirage)]

    ecrire_csv(dossier_sortie / "test_decomposition_couts.csv", lignes)


def figure_erreurs_inclusion(dossier_sortie, split_ref, erreurs, p_inclusion, seed_ref, seuil):
    """Erreurs du test autour de l'inclusion (tirage de référence) : résumé dans le terminal
    et planche d'images test_erreurs_inclusion.png.

    Chaque image porte la probabilité d'inclusion donnée par le modèle, à comparer au seuil.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, _ = split_ref
    y_test = np.asarray(y_test)
    idx_rare = config.RARES["classe_rare"]

    # Marge autour du seuil : à quel point les décisions sont serrées
    p_vraies = p_inclusion[y_test == idx_rare]
    p_autres = p_inclusion[y_test != idx_rare]
    print(f"\n=== Phase 6 : erreurs sur l'inclusion (test, tirage {seed_ref}, seuil {seuil:g}) ===")
    print(f"  probabilité d'inclusion des 100 vraies inclusions : minimum {p_vraies.min():.3f}, "
          f"{int(np.sum(p_vraies < 0.5))} sous 0,5, {int(np.sum(p_vraies < 2 * seuil))} sous {2 * seuil:g}")
    print(f"  autres types au-dessus du seuil : {int(np.sum(p_autres >= seuil))} ; "
          f"au-dessus de {seuil / 2:g} : {int(np.sum(p_autres >= seuil / 2))}")

    if not erreurs:
        print("  Aucune erreur autour de l'inclusion sur ce tirage.")
        return

    # Planche d'images : une vignette par erreur, titrée par le système, le vrai type, le type prédit
    _, _, ds_test = preparer_datasets(X_train, y_train, X_val, y_val, X_test, y_test)
    nb_colonnes = min(5, len(erreurs))
    nb_lignes = int(np.ceil(len(erreurs) / nb_colonnes))
    fig, axes = plt.subplots(nb_lignes, nb_colonnes, figsize=(3 * nb_colonnes, 3.6 * nb_lignes),
                             squeeze=False, layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, e in zip(axes.ravel(), erreurs):
        ax.imshow(ds_test.image_brute(e["index_test"]).convert("L"), cmap="gray")
        ax.set_title(f"{e['systeme']} : {e['sorte']}\n{e['vrai']} -> {e['predit']}\n"
                     f"p(inclusion) = {e['p_inclusion']:.3f}", fontsize=8)
    fig.suptitle(f"Erreurs autour de l'inclusion sur le test (tirage {seed_ref}, seuil {seuil:g})", fontsize=10)
    chemin = dossier_sortie / "test_erreurs_inclusion.png"
    fig.savefig(chemin, dpi=120)
    plt.close(fig)
    print(f"  Planche d'images : {chemin}")


##########################################################
# Phase 7 : autres réseaux et tableaux des écarts
##########################################################

def afficher_autre_modele(nom, dimension, complet, reduit, avec_seuil, seuil, seuil_fige):
    """Résumé dans le terminal d'un autre réseau (CLIP, DINOv2) sur la validation, tirage par tirage."""
    alertes = [m["nb_predits_rares"] - m["vp"] for m in avec_seuil]
    print(f"\n[{nom}] dimension {dimension}")
    print(f"  inclusions sur 30, aucune classe rare : {', '.join(str(m['vp']) for m in complet)}")
    print(f"  inclusions sur 30, une classe rare    : {', '.join(str(m['vp']) for m in reduit)}")
    print(f"  avec le seuil choisi ({seuil:g})        : {', '.join(str(m['vp']) for m in avec_seuil)} "
          f"inclusions, {', '.join(map(str, alertes))} fausses alertes, "
          f"coût moyen {np.mean([m['cout'] for m in avec_seuil]):.0f} € par tirage")

    if seuil_fige is None:
        print(f"  -> Seuil choisi sur la validation : {seuil:g}. Le figer dans "
              f"config.RARES['seuils_autres_modeles'] avant de mesurer le test.")
    elif abs(seuil_fige - seuil) > 1e-9:
        print(f"  -> Attention : seuil figé ({seuil_fige:g}) différent du seuil choisi ({seuil:g}).")


def etendue(valeurs, decimales=0):
    """« moyenne (min à max) », ou la valeur seule si elle ne varie pas."""
    moyenne, mini, maxi = np.mean(valeurs), min(valeurs), max(valeurs)
    if mini == maxi:
        return f"{mini:.{decimales}f}"
    return f"{moyenne:.{decimales + 1}f} ({mini:.{decimales}f} à {maxi:.{decimales}f})"


def ecrire_tableau_ecarts(dossier_sortie, nom_fichier, titre, lignes_methodes, nb_images):
    """Tableau « aucune classe rare » contre « une classe rare », et l'écart, par méthode.

    lignes_methodes : (méthode, métriques complet, métriques réduit, nom de la solution,
    métriques réduit + solution), chaque liste de métriques ayant un élément par tirage.
    L'écart est calculé tirage par tirage (même graine), puis résumé.
    """
    print(f"\n=== {titre} ===")
    print("Inclusions reconnues et coût pour 100 tôles : aucune classe rare -> une classe rare (écart), "
          "puis avec la solution")
    lignes = []
    for methode, complet, reduit, solution, avec_solution in lignes_methodes:
        vp_c, vp_r = [m["vp"] for m in complet], [m["vp"] for m in reduit]
        cout_c = [m["cout"] * 100 / nb_images for m in complet]
        cout_r = [m["cout"] * 100 / nb_images for m in reduit]
        ecart_vp = [r - c for c, r in zip(vp_c, vp_r)]
        ecart_cout = [r - c for c, r in zip(cout_c, cout_r)]
        vp_s = [m["vp"] for m in avec_solution]
        cout_s = [m["cout"] * 100 / nb_images for m in avec_solution]
        total = complet[0]["nb_vrais_rares"]

        lignes.append({
            "methode": methode,
            "inclusions_sans_classe_rare": etendue(vp_c),
            "inclusions_une_classe_rare": etendue(vp_r),
            "ecart_inclusions": etendue(ecart_vp),
            "cout_100_sans_classe_rare": etendue(cout_c),
            "cout_100_une_classe_rare": etendue(cout_r),
            "ecart_cout_100": etendue(ecart_cout),
            "solution": solution,
            "inclusions_avec_solution": etendue(vp_s),
            "cout_100_avec_solution": etendue(cout_s),
            "nb_inclusions": total,
        })
        print(f"  {methode:16s} | inclusions sur {total} : {etendue(vp_c)} -> {etendue(vp_r)} "
              f"(écart {etendue(ecart_vp)}) | coût : {etendue(cout_c)} € -> {etendue(cout_r)} € "
              f"(écart {etendue(ecart_cout)} €) | {solution} : {etendue(vp_s)} inclusions, "
              f"{etendue(cout_s)} €")

    ecrire_csv(dossier_sortie / nom_fichier, lignes)
