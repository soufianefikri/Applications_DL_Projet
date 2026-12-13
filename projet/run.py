"""
Point d'entrée du pipeline du projet.

Commandes (depuis la racine du dépot) :

- Tout relancer : 
    uv run python projet/run.py
- Relancer seulement une partie du projet (par exemple, les pompes/séries temporelles) :
    uv run python projet/run.py --parties pompes
- Refaire les entraînements au lieu de charger les poids :
    uv run python projet/run.py --reentrainer

Chaque partie est un module indépendant qui expose executer(reentrainer: bool) -> dict. 
Une partie ne lit jamais les sorties d'une autre.
Ce qui est partagé entre les parties est dans par config.py, communs/ et cache/.
"""

import argparse
import importlib
import sys
import time

import config

# Nom de la partie -> module qui la contient (importé seulement si la partie est lancée).
PARTIES = {
    "inspection": "inspection.pipeline",
    "rares": "rares.pipeline",
    "pompes": "pompes.pipeline",
}


class Logs:
    """Écrit tout ce qui s'affiche dans le terminal, aussi dans sorties/logs.txt."""

    def __init__(self, chemin):
        self.terminal = sys.stdout
        self.fichier = open(chemin, "w", encoding="utf-8")

    def write(self, texte):
        self.terminal.write(texte)
        self.fichier.write(texte)

    def flush(self):
        self.terminal.flush()
        self.fichier.flush()


def lire_arguments():
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--parties", nargs="+", choices=list(PARTIES), default=list(PARTIES),
                        help="parties à lancer (toutes par défaut)")
    parser.add_argument("--reentrainer", action="store_true",
                        help="ignore les poids sauvegardés dans modeles/ et refait les entraînements")
    return parser.parse_args()

def main():
    args = lire_arguments()
    sys.stdout = Logs(config.SORTIES / "logs.txt")

    durees = {}
    debut_total = time.time()

    for nom in args.parties:
        print(f"\n===== {nom} =====")
        debut = time.time()

        # Import tardif : lancer une partie ne charge pas les dépendances des autres.
        module = importlib.import_module(PARTIES[nom])
        module.executer(reentrainer=args.reentrainer)

        durees[nom] = time.time() - debut
        print(f"[{nom}] terminé en {durees[nom]:.0f} s")

    print("\n===== Bilan =====")
    for nom, duree in durees.items():
        print(f"{nom:<12} {duree:>6.0f} s")
    print(f"{'total':<12} {time.time() - debut_total:>6.0f} s")
    print(f"Résultats dans {config.SORTIES}")


if __name__ == "__main__":
    main()
