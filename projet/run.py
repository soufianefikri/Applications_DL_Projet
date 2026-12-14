"""
Point d'entrée du pipeline du projet.

Commandes (depuis la racine du dépot) :
    uv run python projet/run.py                     # tout relancer rapidement
    uv run python projet/run.py --parties <nom>     # relancer une seule partie parmis : inspection (défauts sur la tôle), pompes, rares (défauts rares)
    uv run python projet/run.py --reentrainer       # refaire tous les entraînements au lieu de charger les poids
    uv run python projet/run.py --regler            # refaire tous les réglages de baseline au lieu de charger la configuration fixée dans config.py

Pour démarrer le projet entier à zero (réentraînements forcés et réglages baseline) :
    uv run python projet/run.py --regler --reentrainer

Chaque partie est un module indépendant qui expose executer(reentrainer: bool) -> dict. 
Une partie ne lit jamais les sorties d'une autre.
Ce qui est partagé entre les parties est dans config.py.
"""

import argparse
import importlib
import time

import config

# Nom de la partie -> module qui la contient (importé seulement si la partie est lancée).
PARTIES = {
    "inspection": "inspection.pipeline",
    "rares": "rares.pipeline",
    "pompes": "pompes.pipeline",
}

def lire_arguments():
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--parties", nargs="+", choices=list(PARTIES), default=list(PARTIES), help="parties à lancer (toutes par défaut)")
    parser.add_argument("--reentrainer", action="store_true", help="ignore les poids sauvegardés dans modeles/ et refait les entraînements")
    parser.add_argument("--regler", action="store_true", 
                        help="refait les réglages des baselines sur la validation; garde la meilleure configuration (au lieu de lire la configuration fixée dans config.py)")
    return parser.parse_args()

def main():
    args = lire_arguments()

    durees = {}
    debut_total = time.time()

    for nom in args.parties:
        print(f"\n===== {nom} =====")
        debut = time.time()

        # Import tardif : lancer une partie ne charge pas les dépendances des autres
        module = importlib.import_module(PARTIES[nom])
        module.executer(reentrainer=args.reentrainer, regler_baseline=args.regler)

        durees[nom] = time.time() - debut
        print(f"[{nom}] terminé en {durees[nom]:.0f} s")

    print("\n===== Bilan =====")
    for nom, duree in durees.items():
        print(f"{nom:<12} {duree:>6.0f}s")
    print(f"{'total':<12} {time.time() - debut_total:>6.0f}s")
    print(f"Résultats dans {config.SORTIES}")


if __name__ == "__main__":
    main()
