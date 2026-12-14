"""
Fonctions utilitaires pour la classification des tôles NEU :
descripteurs classiques (HOG+LBP), baseline SVM, modèle de DL tronqué,
évaluation sur le test.
"""
import csv
import time
import itertools as it
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog
from skimage.feature import local_binary_pattern

import config
import tp_utils as tp

# Grille de réglage de la baseline : valeurs à tester sur la validation
# pour retenir la meilleure configuration de la baseline
PARAMS_BASELINE = {
    "taille" : [128, 200], # redimensionnement des images 128x128 ou taille d'origine 200x200
    "pixels_par_cellule": [32, 16, 8]
}
PARAMS_SVM = {
    "C" : [1,10,100],
    "gamma" : ["scale", 0.01, 0.001]
}

PARAMS = config.INSPECTION # tous les hyperparamètres du modèle de DL, choix, etc


##########################################################
# Baseline classique (HOG + LBP + SVM)
##########################################################

def hog_lbp(image, taille: int, pixels_par_cellule: int):
    """
    Descripteur classique d'une image NEU : HOG (formes, contours) + LBP (texture).

    image : PIL.Image -> vecteur numpy de longueur 1814 (HOG + LBP).
    """

    image = image.convert('L').resize((taille,taille)) # redimension
    image_u8 = np.array(image) # uint8, pour le LBP
    image_gray = image_u8 / 255.0 # float normalisé, pour le HOG

    # Histogram Of Gradients
    hog_gray = hog(image_gray,
                   orientations=9,
                   pixels_per_cell=(pixels_par_cellule, pixels_par_cellule),
                   cells_per_block=(2,2)
                  )

    # Local Binary Pattern
    P = 8
    hist_lbp = []
    for R in range(1,6): # 5 rayons de 1 à 5 = 50 dims
        lbp = local_binary_pattern(image_u8, P=P, R=R, method='uniform')
        hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=False)
        hist = hist / hist.sum() # normalisation
        hist_lbp.append(hist)

    return np.concatenate((hog_gray, *hist_lbp))


def decrire(ds_train, ds_val, taille: int, pixels_par_cellule:int):
    """Renvoie les matrices (n_images, dimension) des descripteurs d'une liste d'images pour train et val."""
    f_train = np.stack([hog_lbp(ds_train.image_brute(i), taille, pixels_par_cellule) for i in range(len(ds_train))])
    f_val = np.stack([hog_lbp(ds_val.image_brute(i), taille, pixels_par_cellule) for i in range(len(ds_val))])
    return f_train, f_val


def regler_ou_charger_baseline_classif(ds_train, ds_val, y_train, y_val, regler: bool = False) -> dict:
    """
    Recharge la référence réglée sans deep learning (HOG + LBP + SVM) si elle existe, 
    sinon recherche sur la validation différentes configurations.

    Renvoie un dictionaire contenant :
    - "reglage": les meilleurs paramètres de réglage retenus de la baseline 
    - "modele": le pipeline sklearn entraîné (StandardScaler + SVC) avec ces paramètres
    - "acc_val": accuracy sur la validation avec ce modèle
    - "grille" : historique de toutes les configurations testées
    """
    if regler:
        # toutes les combinaisons possibles de configurations pour la baseline et SVM
        grille_baseline = list(it.product(PARAMS_BASELINE["taille"], PARAMS_BASELINE["pixels_par_cellule"]))
        grille_svm = list(it.product(PARAMS_SVM["C"], PARAMS_SVM["gamma"]))
    else:
        # configuration fixée (listes à un élément unique, juste pour ne pas dupliquer le code dans la boucle)
        grille_baseline = [(PARAMS["baseline_classif_taille"], PARAMS["baseline_classif_ppc"])]
        grille_svm = [(PARAMS["svm_C"], PARAMS["svm_gamma"])]

    lignes = []
    meilleur = None

    for taille, ppc in grille_baseline:
        debut = time.perf_counter()
        X_train, X_val = decrire(ds_train, ds_val, taille, ppc)
        ms_par_image = (time.perf_counter() - debut) / (len(X_train) + len(X_val)) * 1000

        meilleur_bloc = None
        for C, gamma in grille_svm:
            svm = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf"))
            svm.fit(X_train, y_train)
            acc = float(np.mean(svm.predict(X_val) == np.asarray(y_val))) # accuracy

            reglage = {"taille": taille, "pixels_par_cellule": ppc, "C": C, "gamma": gamma}

            lignes.append({**reglage,
                           "accuracy_val": round(acc, 3),
                           "dimension": X_train.shape[1],
                           "ms_par_image": round(ms_par_image, 1)
                          })

            # strictement meilleur : en cas d'égalité, on garde le réglage le plus simple vu avant
            if meilleur is None or acc > meilleur["acc_val"]:
                meilleur = {"reglage": reglage, "modele": svm, "acc_val": acc}
            if meilleur_bloc is None or acc > meilleur_bloc["acc_val"]:
                meilleur_bloc = {"C": C, "gamma": gamma, "acc_val": acc}

        print(f"  taille {taille}, cellules {ppc} px : meilleure accuracy validation "
              f"{meilleur_bloc['acc_val']:.3f} (C={meilleur_bloc['C']}, gamma={meilleur_bloc['gamma']}, "
              f"{ms_par_image:.1f} ms/image)")

    print(f"Référence retenue : {meilleur['reglage']} -> meilleure accuracy validation = {meilleur['acc_val']:.3f}")
    return {**meilleur, "grille": lignes}


##########################################################
# Modèle de DL
##########################################################

def retirer_tete(modele):
    """Remplace la couche de classification par nn.Identity() et renvoie le modèle résultant."""
    for module_name in ["fc", "classifier", "head"]:
        module = getattr(modele, module_name, None) # récupère la couche de classification

        if module is not None:
            setattr(modele, module_name, nn.Identity()) # la remplace par couche identité : sortie = entrée
            # le modèle sort le vecteur d'embeddings au lieu des logits de classe
            return modele
    raise ValueError("La tête n'est pas trouvée.")


def charger_modele_tronque(ds_train, ds_val, y_train, y_val, k: int = PARAMS["classifieur_k"]) -> dict:
    """Charger EfficientNet tronqué + classifieur sur features[:k].
    Renvoie un dictionnaire contenant :
    - "k" : couche où on tronque et l'on positionne le classifieur StandardScaler + LogisticRegression
    - "modele": modèle tronqué
    - "classifieur": le classifieur StandardScaler + LogisticRegression
    - "acc_val" : l'accuracy de validation obtenue
    - "grille" : la ligne de détails pour le comparatif avec la baseline (accuracy val, dimension, ms/image)
    """
    if not 1 <= k <= 8:
        raise ValueError("k doit être un entier compris entre [1, 8].")

    modele_complet = retirer_tete(tp.charger_modele("efficientnet_b0"))

    modele_tronque = nn.Sequential(
        *modele_complet.features[:k], # features[0] à features[k] (exclus)
        nn.AdaptiveAvgPool2d(1), # "sortie moyennée" -> exemple : (N, 112, 7, 7) -> (N, 112, 1, 1)
        nn.Flatten(), # -> retirer les dernière dimensions ,1 -> (N, dim)
    )

    t = time.perf_counter()
    embed_train = tp.extraire_embeddings(modele_tronque, ds_train)
    embed_val = tp.extraire_embeddings(modele_tronque, ds_val)
    ms_par_image = (time.perf_counter() - t) / (len(ds_train) + len(ds_val)) * 1000

    # régression logisitique
    classif = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    classif.fit(embed_train, y_train)

    accuracy = float(np.mean(classif.predict(embed_val) == np.asarray(y_val)))

    ligne = {"accuracy_val" : round(accuracy,3),
              "dimension" : embed_train.shape[1],
              "ms_par_image" : round(ms_par_image, 1)
            }

    modele_retenu = {
        "k" : k,
        "modele": modele_tronque,
        "classifieur" : classif,
        "acc_val" : accuracy
    }

    print(f"Classifieur linéaire sur features[:{k}] (pooling moyen, dim {embed_train.shape[1]}) : "
          f"accuracy validation = {accuracy:.1%} · {ms_par_image:.1f} ms/image")

    return {**modele_retenu, "grille": ligne}

##########################################################
# Test
##########################################################

def predire_test_baseline(ds_test, y_test, baseline: dict):
    """Descripteurs HOG+LBP + SVM sur le test. Renvoie (y_pred, accuracy, ms_par_img)."""
    t = time.perf_counter()

    # Descripteurs du test et embeddings du test
    f_test = np.stack([hog_lbp(ds_test.image_brute(i),
                               baseline["reglage"]["taille"],
                               baseline["reglage"]["pixels_par_cellule"])
                        for i in range(len(ds_test))])

    y_pred = baseline["modele"].predict(f_test)
    ms_par_img = (time.perf_counter() - t) / len(ds_test) * 1000
    acc = float(np.mean(y_pred == np.asarray(y_test))) # accuracy
    return np.asarray(y_pred), f_test.shape[1], acc, ms_par_img

def predire_test_dl(ds_test, y_test, modele: dict):
    """
    Embeddings du modèle + régression logistique, sur le test. 
    Renvoie (y_pred, y_proba, accuracy, ms_par_img).
    """
    t = time.perf_counter()

    # Embeddings du modèle sur le test
    embed_test = tp.extraire_embeddings(modele["modele"], ds_test)

    y_pred = modele["classifieur"].predict(embed_test)
    ms_par_img = (time.perf_counter() - t) / len(ds_test) * 1000
    y_proba = modele["classifieur"].predict_proba(embed_test) # scores de confiance
    acc = float(np.mean(y_pred == np.asarray(y_test))) # accuracy
    return np.asarray(y_pred), y_proba, embed_test.shape[1], acc, ms_par_img

def evaluer_classification(ds_test, y_test, baseline : dict, modele : dict) -> dict:
    """
    Applique les méthodes figées au test et renvoie un dictionnaire contenant un sous-dictionnaire 
    pour chaque méthode ("baseline", "dl"), avec les clés :
    - "y_pred" : prédictions du modèle en question
    - "y_proba" (que pour "dl") : le score de confiance dans la prédiction
    - "accuracy"
    - "ms_par_image" : temps en milisecondes de traitement par image (extraction + prédiction)
    pour le modèle de référence et le modèle de deep learning.
    """

    y_pred_baseline, dim_baseline, acc_baseline, ms_baseline = predire_test_baseline(ds_test, y_test, baseline)
    y_pred_dl, y_proba_dl, dim_dl, acc_dl, ms_dl = predire_test_dl(ds_test, y_test, modele)

    print(f"Modèle de DL sur le test : {acc_dl:.1%} accuracy\n"
          f"Baseline sur le test : {acc_baseline:.1%} accuracy")

    return {"baseline": {"y_pred" : y_pred_baseline, "dimension": dim_baseline, "accuracy" : acc_baseline, "ms_par_image" : ms_baseline},
            "dl": {"y_pred" : y_pred_dl, "y_proba": y_proba_dl, "dimension": dim_dl, "accuracy" : acc_dl, "ms_par_image" : ms_dl}}