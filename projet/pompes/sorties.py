"""
Sorties de la partie pompes : tableaux CSV et figures, tout est écrit dans `projet/sorties/pompes`.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import config

SORTIES = config.SORTIES / "pompes"
SORTIES.mkdir(exist_ok=True)


##########################################################
# Utils communs
##########################################################

def write_csv(lignes: list[dict], path) -> Path:
    """Écrit une liste de dictionnaires (mêmes clés) en CSV, une ligne par dictionnaire."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0]))
        writer.writeheader()
        writer.writerows(lignes)
    print(f"Tableau sauvegardé dans : {path}")
    
    return path


def save_fig(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardée dans : {path}")
    
    return path


def afficher_tableau(lignes: list[dict], titre: str):
    """Affiche une liste de dictionnaires sous forme de tableau dans le terminal."""
    print(f"\n{titre}")
    colonnes = list(lignes[0])
    largeurs = [max(len(str(c)), *(len(str(l[c])) for l in lignes)) for c in colonnes]
    print("  ".join(str(c).ljust(w) for c, w in zip(colonnes, largeurs)))
    for ligne in lignes:
        print("  ".join(str(ligne[c]).ljust(w) for c, w in zip(colonnes, largeurs)))


def ligne_methode(methode: str, evaluation: dict, suffixe: str) -> dict:
    """Une ligne de tableau (une méthode) à partir du résultat de detection.evaluer."""
    return {"methode": methode,
            "seuil": round(evaluation["seuil"], 4),
            f"cout_{suffixe}": round(evaluation["cout"]),
            "pannes_manquees": evaluation["pannes_manquees"],
            "fausses_alertes": evaluation["fausses_alertes"],
            "delai_median_s": evaluation["delai_median_s"]}


##########################################################
# Validation
##########################################################

def sauvegarder_validation(baseline: dict, choix: dict, references: dict):
    """
    Grille de réglage de la baseline, comparatif des méthodes sur la validation
    (avec le seuil retenu pour chacune) et figure coût / seuil.
    choix : {nom de la méthode: résultat de detection.choisir_seuil}
    references : {nom: résultat de detection.references_triviales}, ajoutées au tableau pour situer les coûts
    """
    write_csv(baseline["grille"], SORTIES / "validation_grille_baseline.csv")

    lignes = [ligne_methode(nom, c, "val") for nom, c in {**choix, **references}.items()]
    afficher_tableau(lignes, "Comparatif sur la validation")
    write_csv(lignes, SORTIES / "validation_comparatif.csv")
    for nom, c in choix.items():
        write_csv(c["courbe"], SORTIES / f"validation_courbe_seuil_{nom_fichier(nom)}.csv")

    figure_cout_seuil(choix, references)


def nom_fichier(nom: str) -> str:
    return nom.lower().replace(" ", "_")

def euros(valeur, _=None) -> str:
    """12345 -> '12 345 €' (espaces insécables, lisible sur un axe ou dans un texte)."""
    return f"{valeur:,.0f}\u00a0€".replace(",", "\u00a0")

def figure_cout_seuil(choix: dict, references: dict):
    """
    Coût total sur la validation en fonction du seuil, une case par méthode (les échelles de score diffèrent).
    Le point rouge est le seuil retenu ; les traits gris pointillés sont les deux repères
    sans modèle (jamais d'alerte, toujours en alerte). Le résumé du seuil est affiché sous le graphe.
    """
    fig, axes = plt.subplots(1, len(choix), figsize=(8 * len(choix), 6.8), squeeze=False)
    haut = 1.12 * max(r["cout"] for r in references.values())

    for ax, (nom, c) in zip(axes[0], choix.items()):
        seuils = [l["seuil"] for l in c["courbe"]]
        couts = [l["cout"] for l in c["courbe"]]
        ax.plot(seuils, couts, color="tab:blue", linewidth=2.2, label="coût avec ce modèle")

        # repères : ce que coûterait un système sans modèle
        for nom_ref, r in references.items():
            ax.axhline(r["cout"], color="gray", linestyle=":", linewidth=1.5)
            ax.text(
                0.99,
                r["cout"],
                f"{nom_ref} : {euros(r['cout'])}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=10,
                color="dimgray",
                clip_on=True,
            )

        # seuil retenu (point rouge uniquement sur la courbe)
        ax.plot(c["seuil"], c["cout"], "o", color="tab:red", markersize=10, zorder=5)

        ax.set_xscale("log")
        ax.set_xlim(c["seuil"] / 10, c["seuil"] * 10)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(0, haut)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(euros))
        ax.grid(alpha=0.3)
        ax.set_title(f"{nom} : coût selon le seuil (validation)", fontsize=13)
        ax.set_xlabel(
            "seuil d'alerte (échelle log)\nbas : on alerte souvent    |    haut : on alerte rarement",
            fontsize=10,
            labelpad=8,
        )
        ax.set_ylabel("coût total sur la validation")

        # encadré résumé sous le graphe (hors zone de tracé)
        texte_bas = (
            f"Seuil retenu : {c['seuil']:.3g}  |  Coût : {euros(c['cout'])}\n"
            f"{c['pannes_manquees']} pannes manquées, {c['fausses_alertes']} fausses alertes"
        )
        ax.text(
            0.5,
            -0.24,
            texte_bas,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="tab:red",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "tab:red"},
        )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    save_fig(fig, SORTIES / "validation_cout_seuil.png")


##########################################################
# Test
##########################################################

def sorties_test(evaluations: dict, scores_test: dict, experiences_test: list[dict], references: dict):
    """
    Résultats du test : tableau global, tableau expérience par expérience, figure d'exemples.
    evaluations : {méthode: detection.evaluer(...)} ; scores_test : {méthode: liste de scores par expérience} ;
    references : {nom: résultat de detection.references_triviales}
    """
    lignes = [ligne_methode(nom, e, "test") for nom, e in {**evaluations, **references}.items()]
    afficher_tableau(lignes, f"Résultats sur le test ({len(experiences_test)} expériences)")
    write_csv(lignes, SORTIES / "test_comparatif.csv")

    # une ligne par expérience et par méthode : quelles pannes manquées, quelles fausses alertes, quel délai
    par_experience = []
    for nom, e in evaluations.items():
        for r in e["resultats"]:
            par_experience.append({"experience": r["nom"], "methode": nom, "panne_manquee": int(r["manquee"]),
                                   "fausses_alertes": r["fausses_alertes"], "delai_s": r["delai_s"]})
    write_csv(par_experience, SORTIES / "test_par_experience.csv")

    figure_exemples(evaluations, scores_test, experiences_test)


def figure_exemples(evaluations: dict, scores_test: dict, experiences_test: list[dict]):
    """
    Score d'anomalie dans le temps pour une expérience de test par type (valve1, valve2, other),
    avec le seuil retenu et la zone d'anomalie réelle en gris.
    """
    exemples = []
    for groupe in ("valve1", "valve2", "other"):
        indices = [i for i, exp in enumerate(experiences_test) if exp["nom"].startswith(groupe)]
        if indices:
            exemples.append(indices[0])

    fig, axes = plt.subplots(len(exemples), len(evaluations), figsize=(5.5 * len(evaluations), 2.8 * len(exemples)),
                             squeeze=False)
    for ligne, i in enumerate(exemples):
        exp = experiences_test[i]
        for colonne, (nom, e) in enumerate(evaluations.items()):
            ax = axes[ligne][colonne]
            ax.semilogy(exp["fin"], scores_test[nom][i], linewidth=0.8)
            ax.axhline(e["seuil"], color="tab:red", linestyle="--")
            ax.fill_between(exp["fin"], 0, 1, where=exp["y"] == 1, color="gray", alpha=0.3,
                            transform=ax.get_xaxis_transform())
            ax.set_title(f"{nom} : {exp['nom']}", fontsize=9)
            if ligne == len(exemples) - 1:
                ax.set_xlabel("temps (s)")
    fig.tight_layout()
    
    save_fig(fig, SORTIES / "test_exemples.png")