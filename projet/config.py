"""
Configuration unique du projet Usine 4.0.

Tous les choix fixés du pipeline sont ici : chemins, graine, découpages, hyperparamètres retenus et hypothèses
de coût. 

Un réglage qui change un résultat ne doit pas être écrit en dur ailleurs dans le code.
Les valeurs marquées « À FIXER » restent à décider (sur la validation)
"""

import sys
from pathlib import Path

########################################
# Chemins
########################################

PROJET = Path(__file__).resolve().parent  # dossier projet/
RACINE = PROJET.parent # racine du dépôt

# Les fonctions du cours (outils/tp_utils.py) restent utilisables dans le projet.
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp

MODELES = PROJET / "modeles" # poids des modèles retenus
CACHE = PROJET / "cache" # résultats des calculs longs (embeddings, descripteurs...)
SORTIES = PROJET / "sorties" # métriques, tableaux, figures, cas d'échec

for _dossier in (MODELES, CACHE, SORTIES):
    _dossier.mkdir(exist_ok=True)

NEU = tp.DONNEES / "NEU"

########################################
# Reproductibilité
########################################

GRAINE = 0  # passée à tp.fixer_graine() avant chaque training

################################################################################
# NEU-DET (inspection et défauts rares)
################################################################################



# Découpage unique de NEU
# A passer à tp.charger_neu (classif) / tp.decoupage_neu (pour YOLO)
# à paramètres égaux, les 3 donnent les mêmes images de validation et de test
NEU_N_VAL_PAR_CLASSE = 30
NEU_N_TEST_PAR_CLASSE = 100
NEU_N_TRAIN_PAR_CLASSE = 60

################################################################################
# Partie 1 : inspection des tôles (classification + localisation)
################################################################################

INSPECTION = {
    # Dataset
    "taille_image": 200,
    "augmentation_train": True,

    ### CLASSIF ###

    # params baseline retenus sur la validation, A FIXER
    "baseline_classif_taille": 128, # prétraitement : redimension image
    "baseline_classif_ppc": 32, # pixels par cellule
    "svm_C": 10,
    "svm_gamma": "scale",

    # classification
    "classifieur_k": 7,

    #### LOCALISATION

    # Seuil d'IoU fixe : critère à dépasser pour décider qu'une boîte prédite est comptée comme vrai positive
    # Hypothèse : Un opérateur inspecte le défaut détecté −> il peut le retrouver aisément si la boîte
    # est décalée, du moment que la zone est indiquée avec une erreur d'une demi-taille acceptable
    # de plus sur NEU : les boîtes annotées ne sont déjà pas précises, un IoU exigeant n'aurait pas de sens
    "seuil_iou": 0.3,

    # baseline
    "flou_gaussien": 41,
    "aire_minimale": 200,
    "seuil_k_baseline": 1.5, # seuil sur l'intensité d'écart faisant office de seuil de confiance pour la baseline

    # fine-tuning YOLO
    "yolo_base": "yolov8n.pt", # poids pré-entraînés (COCO) de départ, dans modeles/ à la racine du dépôt
    "yolo_epoques": 20, # nombre d'époques de fine-tuning
    "yolo_taille": 416,  # résolution d'entrée de YOLO (les images NEU font 200x200)
    "yolo_batch": 16,
    "yolo_conf_min": 0.01, # seuil de confiance très bas pour garder toutes les boîtes (seuil retenu choisi sur la validation)
}

########################################
# Partie 2 : défauts rares
########################################

RARES = {
    "classe_rare": 1, # indice de la classe qui sera le défaut rare (1 = inclusion)
    "effectif_rare": 15, # effectif TRAIN de la classe rare
    "k": 5, # nombre de cas similaires montrés au technicien
    "graines": [0, 1, 2, 3, 4],
    # Phase 3 : réglages de la baseline retenus par la recherche en grille (--regler)
    # sur chaque tirage réduit. Sans --regler, la phase 3 les utilise directement.
    "reglages_baseline_reduite": {
        0: {"taille": 128, "pixels_par_cellule": 32, "C": 10, "gamma": 0.001},
        1: {"taille": 128, "pixels_par_cellule": 32, "C": 10, "gamma": 0.001},
        2: {"taille": 128, "pixels_par_cellule": 32, "C": 10, "gamma": 0.001},
        3: {"taille": 128, "pixels_par_cellule": 32, "C": 10, "gamma": 0.001},
        4: {"taille": 128, "pixels_par_cellule": 32, "C": 10, "gamma": "scale"},
    },
    # Configuration figée à la phase 4 (validation) : ne plus modifier après la mesure sur le test
    "solution_dl": {"ponderation": None, "seuil": 0.04},
    "solution_baseline": {"ponderation": None, "bonus": 0.5},
    # Phase 7 : seuils choisis sur la validation (coût minimal), figés avant la mesure du test
    "seuils_autres_modeles": {"CLIP": 0.08, "DINOv2": 0.01},
}

##########################################
# Partie 3 : maintenance des pompes (SKAB)
##########################################

POMPES = {
    "taille_fenetre": 12, # secondes par fenêtre
    "pas": 4, # décalage entre deux fenêtres
    "epoques_ae": 150, # epochs d'entraînement de l'autoencodeur
    "ae_latent": 16, # taille de la couche la plus étroite de l'autoencodeur

    # Découpage par expérience (jamais au hasard) :
    # - entraînement : anomaly-free.csv + le DÉBUT NORMAL (avant la première anomalie) des expériences listées ici ;
    #   le fichier anomaly-free seul ne suffit pas tout seul : il date du 8/02, les valve1 et valve2 du 9/03, et leurs
    #   capteurs (accéléromètres, débit) sont décalés de 40 à 60 écarts-types, même sans anomalie
    # - validation : expériences complètes (réglage de la baseline, choix du seuil)
    # - test : toutes les autres expériences, mesurées une seule fois
    "train": {"valve1": [1, 5, 9, 13], "valve2": [0], "other": [3, 7, 11]},
    "val": {"valve1": [0, 4, 8, 12], "valve2": [1], "other": [1, 5, 9, 13]},

    # Les alertes proches comptent pour un seul déplacement du technicien : on ne va compter pour
    # moins ce nombre de secondes après le dernier déplacement
    "refractaire_alerte": 60,

    # baseline retenue sur la validation
    "baseline_composantes": 2, # dimensions gardées par la PCA
    "baseline_stats": "ms", # "ms" : moyenne + écart-type par capteur ; "msp" : + pente
}

################################################################################
# Hypothèses de coût (dont dépendent les seuils)
################################################################################

COUTS = {
    # Inspection des tôles
    "defaut_tole_manque": 100, # tôle défectueuse livrée/validée à tort
    "fausse_alerte_tole": 10, # tôle saine écartée ou revérifiée

    # Défauts rares
    "rare_mal_identifie" : 95, #inclusion prédite comme un autre type
    "fausse_alerte_rare" :20, # autre type prédit comme inclusion
    "confusion_courante":5, # confusion entre deux types courants

    # Pompes (valeurs explorées dans la brique 3)
    "panne_pompe_manquee": 10_000, # anomalie manquée sur la pombe (panne)
    "fausse_alerte_pompe": 200, # déplacement d'un technicien
}
