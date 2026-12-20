"""
Partie 1 : classification des tôles et localisation des défauts.

Ce fichier orchestre la pipeline. Les fonctions des sous étapes sont réparties dans :
- `classification.py` : descripteurs, baseline SVM, modèle DL, évaluation (classification NEU)
- `localisation.py` : préparation YOLO, métriques de détection, baseline de localisation
- `sorties.py` : écriture des tableaux CSV & figures (tout est dans `/projet/sorties/inspection`)

Usage depuis `/projet` :

uv run python -m inspection.pipeline                    # pipeline complet, pareil que run.py --parties inspection
uv run python -m inspection.pipeline --reentrainer      # pipeline complet en refaisant le fine-tuning de YOLO 
uv run python -m inspection.pipeline <mode>             # une étape individuelle (voir --help)

Expose `executer()` comme point d'accès pour run.py pour exécuter la pipeline entière (localisation + classification).
"""

import json

import config # ajoute outils/ au chemin de recherche
import tp_utils as tp

from . import sorties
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

def preparer_classification(split=None):
    """
    Prépare le jeu NEU-DET pour la classification (split : sortie de preparer_split ou rechargé si absent)
    Renvoie les labels y_train, y_val, y_test et les datasets ds_train, ds_val, ds_test.
    """
    images_train, y_train, images_val, y_val, images_test, y_test, _ = split or preparer_split()
    ds_train, ds_val, ds_test = preparer_datasets(images_train, y_train, images_val, y_val,
                                                images_test, y_test)
    
    print(f"Données prêtes : {len(images_train)} images train, {len(images_val)} images validation, {len(images_test)} images test.")
    return y_train, y_val, y_test, ds_train, ds_val, ds_test


def preparer_localisation(split=None):
    """
    Prépare le jeu YOLO (même découpage que la classification).
    (split : sortie de preparer_split ou rechargé si absent)
    Renvoie (config_yolo, images_val_yolo, images_test_yolo).
    Ce sont les chemins des images DU JEU YOLO : lire_annotations y trouve les labels à côté.
    """
    images_train, _, images_val, _, images_test, _, _ = split or preparer_split()
    config_yolo = preparer_yolo(images_train, images_val, images_test)

    images_train_yolo = tp.lister_images(config_yolo.parent, "train") # juste pour l'effectif, sinon on passe config_yolo pour le train
    images_val_yolo = tp.lister_images(config_yolo.parent, "val") # pour régler la baseline et le seuil de confiance
    images_test_yolo = tp.lister_images(config_yolo.parent, "test") # pour l'évaluation finale, une seule fois

    print(f"Jeu YOLO prêt : {len(images_train_yolo)} images train, {len(images_val_yolo)} images val, {len(images_test_yolo)} images test")
    return config_yolo, images_val_yolo, images_test_yolo


##########################################################
# Pipelines complets : points d'entrée appelés par run.py
##########################################################

def pipeline_classification(split, regler_baseline: bool = False):
    print("\n------------ CLASSIFICATION DU TYPE DE DEFAUT ------------")

    print("\n----- 1. Préparation des données -----")
    y_train, y_val, y_test, ds_train, ds_val, ds_test = preparer_classification(split)
    print("\n----- 2. Baseline HOG+LBP+SVM -----")
    baseline = regler_ou_charger_baseline_classif(ds_train, ds_val, y_train, y_val, regler=regler_baseline)
    print(f"\n----- 2. Modèle DL : EfficientNet-b0 tronqué à features[:{PARAMS['classifieur_k']}] + régression logistique -----")
    modele = charger_modele_tronque(ds_train, ds_val, y_train, y_val, k=PARAMS["classifieur_k"])
    print(f"\n----- 3. Comparatif sur la validation -----")
    sorties.tableau_validation(baseline, modele)
    print(f"\n----- 4. Test -----")
    evaluation = evaluer_classification(ds_test, y_test, baseline, modele)
    sorties.sorties_test_classification(ds_test, y_test, baseline, modele, evaluation)

def pipeline_localisation(split, reentrainer: bool = False, regler_baseline: bool = False):
    print("\n------------ LOCALISATION DU DEFAUT SUR LA TÔLE ------------")

    print("\n----- 1. Préparation du jeu YOLO -----")
    config_yolo, images_val, images_test = preparer_localisation(split)
    print("\n----- 2. Baseline fond local -----")
    baseline = regler_ou_charger_baseline_localisation(images_val, regler=regler_baseline)

    print(f"\n----- 3. Modèle DL : YOLO -----")
    print("3.1 Fine-tuning ou rechargement des poids")
    modele = entrainer_ou_charger_yolo(config_yolo, reentrainer=reentrainer)
    print("3.2 YOLO sur la validation : AP et comptage selon les seuils de confiance")
    resultats_val = resultats_validation_yolo(modele, config_yolo, images_val)
    print("3.3 Choix du seuil de confiance par les coûts (validation)")
    choix = choisir_seuil(images_val, resultats_val["predictions_val"])
    print(f"\n----- 4. Comparatif sur la validation -----")
    sorties.sauvegarder_validation_localisation(images_val, baseline, resultats_val, choix)
    print(f"\n----- 4. Test -----")
    evaluation = evaluer_localisation(images_test, baseline["reglage"], modele, 
                                      choix["seuil_confiance"],
                                      cout_fausse_alerte=choix["cout_fausse_alerte"],
                                      cout_manque=choix["cout_manque"],
                                      config_yolo=config_yolo
                                    )
    sorties.sorties_test_localisation(images_test, baseline["reglage"], choix["seuil_confiance"], evaluation)


def executer(reentrainer: bool = False, regler_baseline: bool = False):
    print("\n\n############### INSPECTION DES TÔLES (NEU-DET) #######################\n\n")
    print(f"Nombre d'images par classe : {config.NEU_N_TRAIN_PAR_CLASSE} train / {config.NEU_N_VAL_PAR_CLASSE} val / {config.NEU_N_TEST_PAR_CLASSE} test, "
          f"graine = {config.GRAINE}")
    print(f"Hypothèses de coûts : tôle défectueuse manquée = {COUTS['defaut_tole_manque']}€, fausse alerte sur un défaut = {COUTS['fausse_alerte_tole']}€")

    split = preparer_split() # chargé une fois pour les 2 parties
    pipeline_classification(split, regler_baseline=regler_baseline)
    pipeline_localisation(split, reentrainer=reentrainer, regler_baseline=regler_baseline)

##########################################################
# DEBUG : classification
##########################################################

def executer_baseline(regler: bool = False) -> dict:
    """Préparation des données + baseline de classification uniquement."""
    y_train, y_val, _, ds_train, ds_val, _ = preparer_classification()
    return regler_ou_charger_baseline_classif(ds_train, ds_val, y_train, y_val, regler=regler)

def executer_modele() -> dict:
    """Préparation + entraînement/chargement du modèle de DL pour la classification uniquement."""
    y_train, y_val, _, ds_train, ds_val, _ = preparer_classification()
    return charger_modele_tronque(ds_train, ds_val, y_train, y_val, k=7)

def executer_test(regler_baseline: bool = False) -> dict:
    """Enchaîne toute la classification jusqu'au test de la baseline + DL."""
    pipeline_classification(preparer_split(), regler_baseline=regler_baseline)

##########################################################
# DEBUG : localisation
##########################################################

def executer_baseline_localisation(regler: bool = False) -> dict:
    """Préparation données + réglage de la baseline de localisation sur la validation"""
    _, images_val_yolo, _ = preparer_localisation()
    return regler_ou_charger_baseline_localisation(images_val_yolo, regler=regler)

def executer_yolo(reentrainer: bool = False) -> dict:
    """Préparation données + fine-tuning (ou rechargement) de YOLO + résultats sur la validation"""
    config_yolo, images_val_yolo, _ = preparer_localisation()
    modele = entrainer_ou_charger_yolo(config_yolo, reentrainer=reentrainer)
    resultats_val = resultats_validation_yolo(modele, config_yolo, images_val_yolo)
    sorties.ap_validation_csv(resultats_val)
    sorties.courbes_entrainement_yolo()
    return resultats_val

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
    choix = choisir_seuil(images_val_yolo, predictions_val, cout_fausse_alerte=cout_fausse_alerte, cout_manque=cout_tole_defectueuse)
    sorties.figure_cout_seuil(choix)
    return choix

def executer_test_localisation(reentrainer: bool = False, regler_baseline: bool = False) -> dict:
    """Toute la localisation jsuqu'au test, avec sorties."""
    pipeline_localisation(preparer_split(), reentrainer=reentrainer, regler_baseline=regler_baseline)

def parse_couts(valeur: str):
    """Parse l'argument --couts "50,100" en (cout_fausse_alerte, cout_tole_defectueuse)."""
    try:
        fausse_alerte, tole_defectueuse = valeur.split(",")
        return float(fausse_alerte), float(tole_defectueuse)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--couts attend deux nombres séparés par une virgule, ex. --couts 50,100 (reçu : {valeur!r})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline d'inspection des tôles. Sans mode : pipeline complet.")
    parser.add_argument("--reentrainer", action="store_true", help="Pipeline complet : refaire le fine-tuning de YOLO même si les poids existent déjà.")
    parser.add_argument("--regler", action="store_true", help="Réglage de la baseline : recherche sur la grille au lieu de la version fixée dans config.")
    sub = parser.add_subparsers(dest="mode", required=False, title="modes de debug (une étape individuelle)")

    # uv run python -m inspection.pipeline cla-baseline [--regler]
    p_baseline = sub.add_parser("cla-baseline", help="Classification : Baseline seule (HOG+LBP+SVM).")
    p_baseline.add_argument("--regler", action="store_true", help="Recherche sur la grille au lieu de la version fixée dans config.")

    # uv run python -m inspection.pipeline cla-modele
    p_modele = sub.add_parser("cla-modele", help="Classification :  Modèle DL seul.")

    # uv run python -m inspection.pipeline cla-test [--regler]
    p_modele = sub.add_parser("cla-test", help="Classification : Modèle vs baseline jusqu'au test.")
    p_modele.add_argument("--regler", action="store_true", help="Réglage de la baseline : recherche sur la grille au lieu de la version fixée dans config.")

    # uv run python -m inspection.pipeline loc-baseline [--regler]
    p_loc_baseline = sub.add_parser("loc-baseline", help="Localisation : baseline (fond local) seule")
    p_loc_baseline.add_argument("--regler", action="store_true", help="Recherche sur la grille au lieu de la version fixée dans config.")

    # uv run python -m inspection.pipeline loc-yolo [--reentrainer]
    p_yolo = sub.add_parser("loc-yolo", help="Localisation : fine-tuning ou rechargement de YOLO seul.")
    p_yolo.add_argument("--reentrainer", action="store_true", help="Refaire le fine-tuning même si les poids existent.")

    # uv run python -m inspection.pipeline loc-seuil [--couts 50,100]
    p_seuil = sub.add_parser("loc-seuil", help="Localisation : choix du seuil de confiance de YOLO par les coûts (validation).")
    p_seuil.add_argument("--couts", type=parse_couts, metavar="FAUSSE_ALERTE,DEFAUT_MANQUE",
                         help="Coûts customisés pour (fausse alerte, tôle défectueuse), ex. --couts 50,100.")

    # uv run python -m inspection.pipeline loc-test [--reentrainer]
    p_loc_test = sub.add_parser("loc-test", help="Localisation : baseline vs YOLO sur le test.")
    p_loc_test.add_argument("--reentrainer", action="store_true", help="Refaire le fine-tuning même si les poids existent.")
    p_loc_test.add_argument("--regler", action="store_true", help="Réglage de la baseline : recherche sur la grille au lieu de la version fixée dans config.")

    args = parser.parse_args()

    if args.mode is None:
        executer(reentrainer=args.reentrainer, regler_baseline=args.regler)
    elif args.mode == "cla-baseline":
        executer_baseline(regler=args.regler)
    elif args.mode == "cla-modele":
        executer_modele()
    elif args.mode == "cla-test":
        executer_test(regler_baseline=args.regler)
    elif args.mode == "loc-baseline":
        executer_baseline_localisation(regler=args.regler)
    elif args.mode == "loc-yolo":
        executer_yolo(reentrainer=args.reentrainer)
    elif args.mode == "loc-seuil":
        if args.couts is None:
            executer_seuil_yolo()
        else:
            executer_seuil_yolo(cout_fausse_alerte=args.couts[0], cout_tole_defectueuse=args.couts[1])
    elif args.mode == "loc-test":
        executer_test_localisation(reentrainer=args.reentrainer, regler_baseline=args.regler)