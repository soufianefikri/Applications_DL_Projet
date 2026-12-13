"""
Partie 1 : classification des tôles et localisation des défauts.

Ce fichier orchestre la pipeline. Les fonctions utilitaires sont réparties dans :
- classification.py : descripteurs, baseline SVM, modèle DL, évaluation (classification NEU)
- localisation.py  : préparation YOLO, métriques de détection, baseline de localisation
"""
import json

import config # ajoute outils/ au chemin de recherche
import tp_utils as tp

from .classification import (
    regler_ou_charger_baseline_classif,
    charger_modele_tronque,
    evaluer_classification,
)

from .localisation import (
    preparer_yolo,
    regler_ou_charger_baseline_localisation,
    entrainer_ou_charger_yolo,
    resultats_validation_yolo,
    predire_yolo,
    choisir_seuil,
    evaluer_localisation
)


# Dossiers
SORTIES = config.SORTIES / "inspection"
SORTIES.mkdir(exist_ok=True)
POIDS = config.MODELES / "nom_modele.pt"
PARAMS = config.INSPECTION # tous les hyperparamètres du modèle de DL, choix, etc
COUTS = config.COUTS

##########################################################
# Préparation des données de train / val / test
##########################################################
def preparer_split():
    """
    Charge les données et renvoie les données de train / val / test.
    Renvoie (images_train, y_train, images_test, y_test, classes).
    classe contient la liste du nom des classes.
    y_val, y_train, y_test : les vrais labels/classes des images.
    """
    images_train, y_train, images_val, y_val, images_test, y_test, classes = tp.charger_neu(n_train_par_classe=config.NEU_N_TRAIN_PAR_CLASSE,
                                                                                            n_val_par_classe=config.NEU_N_VAL_PAR_CLASSE,
                                                                                            n_test_par_classe=config.NEU_N_TEST_PAR_CLASSE,
                                                                                            graine=config.GRAINE)
    return images_train, y_train, images_val, y_val, images_test, y_test, classes


def preparer_datasets(images_train, y_train, images_val, y_val, images_test, y_test):
    """
    Enveloppe les images + labels en datasets PyTorch pour être itérables.
    Renvoie (ds_train, ds_val, ds_test).
    """
    ds_train = tp.DatasetImages(images_train, y_train, tp.transformation(200, augmentation=config.INSPECTION["augmentation_train"]))
    ds_val = tp.DatasetImages(images_val, y_val, tp.transformation(200))
    ds_test = tp.DatasetImages(images_test, y_test, tp.transformation(200))
    return ds_train, ds_val, ds_test


##########################################################
# Cas d'échecs et sauvegarde des résultats
##########################################################

def analyser_echecs(test, resultats):
    """Enregistre les erreurs (figures, tableau) et leur coût dans SORTIES"""
    pass


def sauvegarder(resultats: dict):
    """Ecrit les métriques (JSON) et le tableau comparatif (CSV) dans SORTIES"""
    with open(SORTIES / "metriques.json", "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=2, ensure_ascii=False)
    pass


##########################################################
# Point d'entrée appelé par run.py
##########################################################

def executer_pipeline(reentrainer: bool = False):
    # TODO
    pass

##########################################################
# DEBUG
##########################################################

def preparer_classification():
    """
    Prépare le jeu NEU-DET pour la classification.
    Renvoie les labels y_train, y_val, y_test et les datasets ds_train, ds_val, ds_test.
    """
    images_train, y_train, images_val, y_val, images_test, y_test, _ = preparer_split()
    ds_train, ds_val, ds_test = preparer_datasets(images_train, y_train, images_val, y_val,
                                                images_test, y_test)
    
    print(f"Données prêtes : {len(images_train)} images train, {len(images_val)} images validation, {len(images_test)} images test.")
    return y_train, y_val, y_test, ds_train, ds_val, ds_test


def executer_baseline(regler: bool = False) -> dict:
    """Préparation des données + baseline de classification uniquement."""
    y_train, y_val, _, ds_train, ds_val, _ = preparer_classification()
    return regler_ou_charger_baseline_classif(ds_train, ds_val, y_train, y_val, regler=regler)


def executer_modele() -> dict:
    """Préparation + entraînement/chargement du modèle de DL pour la classification uniquement."""
    y_train, y_val, _, ds_train, ds_val, _ = preparer_classification()
    return charger_modele_tronque(ds_train, ds_val, y_train, y_val, k=7)

def executer_test() -> dict:
    """Enchaîne toute la classification jusqu'au test de la baseline + DL."""
    y_train, y_val, y_test, ds_train, ds_val, ds_test = preparer_classification()

    print("--------- Baseline ---------")
    baseline = regler_ou_charger_baseline_classif(ds_train, ds_val, y_train, y_val)
    print("--------- Modèle Deep Learning ---------")
    modele_dl = charger_modele_tronque(ds_train, ds_val, y_train, y_val, k=7)
    print("--------- Test ---------")
    return evaluer_classification(ds_test, y_test, baseline, modele_dl)

##########################################################
# DEBUG : localisation
##########################################################

def preparer_localisation():
    """
    Prépare le jeu YOLO (même découpage que la classification).
    Renvoie (config_yolo, images_val_yolo, images_test_yolo).
    Ce sont les chemins des images DU JEU YOLO : lire_annotations y trouve les labels à côté.
    """
    images_train, _, images_val, _, images_test, _, _ = preparer_split()
    config_yolo = preparer_yolo(images_train, images_val, images_test)

    images_train_yolo = tp.lister_images(config_yolo.parent, "train") # juste pour l'effectif, sinon on passe config_yolo pour le train
    images_val_yolo = tp.lister_images(config_yolo.parent, "val") # pour régler la baseline et le seuil de confiance
    images_test_yolo = tp.lister_images(config_yolo.parent, "test") # pour l'évaluation finale, une seule fois

    print(f"Jeu YOLO prêt : {len(images_train_yolo)} images train, {len(images_val_yolo)} images val, {len(images_test_yolo)} images test")
    return config_yolo, images_val_yolo, images_test_yolo


def executer_baseline_localisation() -> dict:
    """Préparation données + réglage de la baseline de localisation sur la validation"""
    _, images_val_yolo, _ = preparer_localisation()
    return regler_ou_charger_baseline_localisation(images_val_yolo)


def executer_yolo(reentrainer: bool = False) -> dict:
    """Préparation données + fine-tuning (ou rechargement) de YOLO + résultats sur la validation"""
    config_yolo, images_val_yolo, _ = preparer_localisation()
    modele = entrainer_ou_charger_yolo(config_yolo, reentrainer=reentrainer)
    return resultats_validation_yolo(modele, config_yolo, images_val_yolo)


def executer_seuil_yolo(cout_fausse_alerte: int = COUTS["fausse_alerte_tole"], 
                        cout_tole_defectueuse: int = COUTS["defaut_tole_manque"]) -> dict:
    """
    Choix du seuil de confiance de YOLO par les coûts, sur la validation (poids déjà entraînés).
    Paramètres facultatifs si on veut tester d'autres hypothèses de coûts : 
    coûts d'une fausse alerte et coût d'une tôle défectueuse.
    """
    config_yolo, images_val_yolo, _ = preparer_localisation()
    modele = entrainer_ou_charger_yolo(config_yolo)
    predictions_val = predire_yolo(modele, images_val_yolo)
    return choisir_seuil(images_val_yolo, predictions_val, cout_fausse_alerte, cout_tole_defectueuse)

def parse_couts(valeur: str):
    """Parse l'argument --couts "50,100" en (cout_fausse_alerte, cout_tole_defectueuse)."""
    try:
        fausse_alerte, tole_defectueuse = valeur.split(",")
        return float(fausse_alerte), float(tole_defectueuse)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--couts attend deux nombres séparés par une virgule, ex. --couts 50,100 (reçu : {valeur!r})"
        )


def executer_test_localisation(reentrainer: bool = False) -> dict:
    """
    Enchaîne toute la localisation jusqu'au test.
    Réglage de la baseline et du seuil de YOLO sur la validation, puis une évaluation sur le test.
    """
    config_yolo, images_val_yolo, images_test_yolo = preparer_localisation()

    print("--------- Baseline (validation) ---------")
    baseline = regler_ou_charger_baseline_localisation(images_val_yolo)

    print("--------- YOLO (validation) ---------")
    modele = entrainer_ou_charger_yolo(config_yolo, reentrainer=reentrainer)
    seuil = choisir_seuil(images_val_yolo, predire_yolo(modele, images_val_yolo)) # que les couts par défaut ici

    print("--------- Test ---------")
    resultats, _predictions = evaluer_localisation(images_test_yolo, 
                                                   baseline["reglage"], 
                                                   modele,
                                                   seuil["seuil_confiance"])
    
    return resultats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test de la pipeline d'inspection des tôles (debug).")
    sub = parser.add_subparsers(dest="mode", required=True)

    # uv run python -m inspection.pipeline baseline [--regler]
    p_baseline = sub.add_parser("cla-baseline", help="Classification : Baseline seule (HOG+LBP+SVM).")
    p_baseline.add_argument("--regler", action="store_true", help="Recherche sur la grille au lieu de la version fixée dans config.")

    # uv run python -m inspection.pipeline modele
    p_modele = sub.add_parser("cla-modele", help="Classification :  Modèle DL seul.")

    # uv run python -m inspection.pipeline test
    p_modele = sub.add_parser("cla-test", help="Classification : Tests du modèle vs baseline.")

    # uv run python -m inspection.pipeline loc-baseline
    sub.add_parser("loc-baseline", help="Localisation : baseline (fond local) seule")

    # uv run python -m inspection.pipeline yolo [--reentrainer]
    p_yolo = sub.add_parser("loc-yolo", help="Localisation : fine-tuning ou rechargement de YOLO seul.")
    p_yolo.add_argument("--reentrainer", action="store_true", help="Refaire le fine-tuning même si les poids existent.")

    # uv run python -m inspection.pipeline loc-seuil [--couts 50,100]
    p_seuil = sub.add_parser("loc-seuil", help="Localisation : choix du seuil de confiance de YOLO par les coûts (validation).")
    p_seuil.add_argument("--couts", type=parse_couts, metavar="FAUSSE_ALERTE,DEFAUT_MANQUE",
                         help="Coûts customisés pour (fausse alerte, tôle défectueuse), ex. --couts 50,100.")

    # uv run python -m inspection.pipeline loc-test [--reentrainer]
    p_loc_test = sub.add_parser("loc-test", help="Localisation : baseline vs YOLO sur le test.")
    p_loc_test.add_argument("--reentrainer", action="store_true", help="Refaire le fine-tuning même si les poids existent.")

    # uv run python -m inspection.pipeline tout
    #p_tout = sub.add_parser("tout", help="Pipeline complet.")
    #p_tout.add_argument("--reentrainer", action="store_true")

    args = parser.parse_args()

    if args.mode == "cla-baseline":
        executer_baseline(regler=args.regler)
    elif args.mode == "cla-modele":
        executer_modele()
    elif args.mode == "cla-test":
        executer_test()
    elif args.mode == "loc-baseline":
        executer_baseline_localisation()
    elif args.mode == "loc-yolo":
        executer_yolo(reentrainer=args.reentrainer)
    elif args.mode == "loc-seuil":
        if args.couts is None:
            executer_seuil_yolo()
        else:
            executer_seuil_yolo(cout_fausse_alerte=args.couts[0], cout_tole_defectueuse=args.couts[1])
    elif args.mode == "loc-test":
        executer_test_localisation(reentrainer=args.reentrainer)
    
    #elif args.mode == "tout":
        #executer_pipeline(reentrainer=args.reentrainer)