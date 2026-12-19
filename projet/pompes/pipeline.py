"""
Partie 3 : maintenance des pompes (détection d'anomalies sur les séries temporelles SKAB).

Ce fichier orchestre la pipeline. Les fonctions des sous étapes sont réparties dans :
- `donnees.py` : chargement de SKAB, découpage par expérience, normalisation, fenêtres
- `detection.py` : baseline PCA, autoencodeur, évaluation par expérience, choix du seuil par les coûts
- `sorties.py` : écriture des tableaux CSV & figures (tout est dans `/projet/sorties/pompes`)

Usage depuis `/projet` :

uv run python -m pompes.pipeline                  # pipeline complet, pareil que run.py --parties pompes
uv run python -m pompes.pipeline --reentrainer    # en refaisant l'entraînement de l'autoencodeur
uv run python -m pompes.pipeline --regler         # en refaisant le réglage de la baseline

Expose `executer()` comme point d'accès pour run.py.
"""
import argparse

import config
import tp_utils as tp

from . import sorties
from .donnees import preparer_donnees
from .detection import (
    regler_ou_charger_baseline,
    scores_baseline,
    entrainer_ou_charger_ae,
    scores_ae,
    choisir_seuil,
    evaluer,
    references_triviales,
)

COUTS = config.COUTS


def executer(reentrainer: bool = False, regler_baseline: bool = False):
    print("\n\n############### MAINTENANCE DES POMPES (SKAB) #######################\n\n")
    print(f"Hypothèses de coûts : panne manquée = {COUTS['panne_pompe_manquee']}€, "
          f"fausse alerte (déplacement) = {COUTS['fausse_alerte_pompe']}€, graine = {config.GRAINE}")
    tp.fixer_graine(config.GRAINE)

    print("----- 1. Préparation des données -----")
    donnees = preparer_donnees()

    print("----- 2. Baseline : statistiques de fenêtre + PCA -----")
    baseline = regler_ou_charger_baseline(donnees, regler=regler_baseline)

    print("----- 3. Modèle DL : autoencodeur -----")
    ae = entrainer_ou_charger_ae(donnees["X_train"], reentrainer=reentrainer)

    # nom de la méthode -> fonction qui donne le score d'anomalie de fenêtres
    methodes = {"Baseline PCA": lambda X: scores_baseline(baseline, X),
                "Autoencodeur": lambda X: scores_ae(ae, X)}

    print("----- 4. Choix du seuil par les coûts (validation) -----")
    choix = {}
    for nom, fonction_score in methodes.items():
        print(f"\n{nom}")
        scores_val = [fonction_score(exp["X"]) for exp in donnees["val"]]
        choix[nom] = choisir_seuil(scores_val, donnees["val"])
    references_val = references_triviales(donnees["val"])
    for nom, r in references_val.items():
        print(f"\n{nom} : coût validation {r['cout']:.0f}€")
    sorties.sauvegarder_validation(baseline, choix, references_val)

    print("----- 5. Test (une seule fois) -----")
    scores_test, evaluations = {}, {}
    for nom, fonction_score in methodes.items():
        scores_test[nom] = [fonction_score(exp["X"]) for exp in donnees["test"]]
        evaluations[nom] = evaluer(scores_test[nom], donnees["test"], choix[nom]["seuil"])
    sorties.sorties_test(evaluations, scores_test, donnees["test"], references_triviales(donnees["test"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de maintenance des pompes.")
    parser.add_argument("--reentrainer", action="store_true", help="Refaire l'entraînement de l'autoencodeur même si les poids existent.")
    parser.add_argument("--regler", action="store_true", help="Réglage de la baseline : recherche sur la grille au lieu de la version fixée dans config.")
    args = parser.parse_args()
    executer(reentrainer=args.reentrainer, regler_baseline=args.regler)