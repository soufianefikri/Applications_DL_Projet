"""
Fonctions utilitaires pour la localisation des défauts (YOLO) :
préparation du jeu YOLO, métriques de détection (IoU, précision/rappel),
baseline par écart au fond local, et fonctions de comptage agrégé.
"""
import shutil
import time
import itertools as it
import numpy as np
import cv2

import config
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

import tp_utils as tp


PARAMS = config.INSPECTION # tous les hyperparamètres du modèle de DL, choix, etc

# Grille de réglage de la baseline : valeurs à tester sur la validation
# pour retenir la meilleure configuration de la baseline
GRILLE_BASELINE_LOC = {
    "flou_gaussien" : [9, 15, 27, 41], # écart-type du flou gaussien qui estime le fond local (px)
    "k": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], # seuil sur l'écart au fond : moyenne + k écarts-types
    "aire_min" : [50, 80, 100, 130, 150, 180, 200] # aire minimale d'une composante pour devenir une boîte (px)
}

##########################################################
# Préparation du dataset pour YOLO
##########################################################

def tag_decoupage() -> str:
    """
    Nom court du découpage NEU courant, par exemple "tr60_va30_te100_g0".

    Il entre dans le nom du jeu YOLO et des poids : si le découpage change dans config.py,
    on ne relit jamais un jeu ou des poids construits sur un autre découpage.
    """
    return (f"tr{config.NEU_N_TRAIN_PAR_CLASSE}_va{config.NEU_N_VAL_PAR_CLASSE}"
            f"_te{config.NEU_N_TEST_PAR_CLASSE}_g{config.GRAINE}")


def preparer_yolo(images_train, images_val, images_test):
    """
    Construit le jeu NEU-DET pour YOLO (même découpage train / val / test que la classification).
    Le jeu pour YOLO est enregistré dans cache/ et se reconstruit s'il manque.
    Renvoie le chemin du config.yaml à passer à YOLO.
    """

    parties = ({p.stem: "train" for p in images_train}
               | {p.stem: "val" for p in images_val}
               | {p.stem: "test" for p in images_test})

    # le nom du dossier dépend du découpage, donc changer config.py ne relit jamais un jeu périmé
    # exemple : "neu-yolo_tr60_va30_te100_g0"
    cible = config.CACHE / f"neu-yolo_{tag_decoupage()}"

    # chemin vers le fichier config.yaml du jeu de données YOLO utilisé
    config_yolo = cible / "config.yaml" # écrit en dernier par voc_vers_yolo

    if config_yolo.exists(): # recharger la config déjà existante
        return config_yolo
    if cible.exists(): # construction interrompue, repartir d'un dossier vide
        shutil.rmtree(cible)

    print(f"Conversion des annotations VOC au format YOLO dans {cible}")
    tp.voc_vers_yolo(config.NEU, cible, tp.NEU_CLASSES, parties=parties)

    # Vérification : chaque partie YOLO contient exactement les images de la classification
    for partie, images in (("train", images_train), ("val", images_val), ("test", images_test)):
        n = len(tp.lister_images(cible, partie))
        if n != len(images):
            shutil.rmtree(cible)
            raise RuntimeError(f"Jeu YOLO incohérent : {n} images en {partie}, {len(images)} attendues.")
    return config_yolo


##########################################################
# Métriques de détection
##########################################################

def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1]."""
    def area(box):
        x1, y1, x2, y2 = box
        return (x2 - x1) * (y2 - y1)

    x1_a, y1_a, x2_a, y2_a = boite_a
    x1_b, y1_b, x2_b, y2_b = boite_b

    x_left = max(x1_a, x1_b)
    y_top = max(y1_a, y1_b)
    x_right = min(x2_a, x2_b)
    y_bottom = min(y2_a, y2_b)

    width = max(0, x_right - x_left)
    height = max(0, y_bottom - y_top)

    intersection = width * height
    union = area(boite_a) + area(boite_b) - intersection

    if union == 0.0:
        return 0.0

    return intersection / union


def boites_depuis_masque(masque, aire_min):
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels."""
    n, etiquettes, stats, centres = cv2.connectedComponentsWithStats(
        masque.astype(np.uint8),
        connectivity=8
    )

    boites = []

    # commence à 1 pour ignorer la composante 0 = le fond
    for i in range(1, n):
        x, y, l, h, aire = stats[i]

        # ignorer les composantes trop petites
        if aire < aire_min:
            continue

        # Ajouter la boîte au format [x1, y1, x2, y2]
        boites.append([x, y, x + l, y + h])

    return boites


def evaluer_detections(predictions, verites):
    """
    predictions : liste de (boite, score) ; verites : liste de boîtes. 
    Renvoie tp, fp, fn, precision, rappel.
    """

    # trier les prédictions par score décroissant
    predictions = sorted(predictions, key=lambda p: p[1], reverse=True)

    # indices des vérités déjà associées à une prédiction
    associees = set()

    tp = 0
    fp = 0

    # parcourir les prédictions par score décroissant
    for boite_pred, _score in predictions:
        best_iou = -1.0
        best_verite = None

        # Chercher la vérité non associée avec la meilleure IoU
        for i, boite_verite in enumerate(verites):
            if i in associees:
                continue

            score_iou = iou(boite_pred, boite_verite)

            if score_iou > best_iou:
                best_iou = score_iou
                best_verite = i

        # associer la prédiction à la vérité si le seuil d'iou est atteint
        if best_verite is not None and best_iou >= PARAMS["seuil_iou"]:
            tp += 1
            associees.add(best_verite)
        else:
            fp += 1

    # les vérités non associées = faux négatifs
    fn = len(verites) - len(associees)

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0.0

    if tp + fn > 0:
        rappel = tp / (tp + fn)
    else:
        rappel = 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "rappel": rappel
    }


##########################################################
# Baseline classique de localisation
##########################################################

def ecarts_fond_local(images, sigma: int):
    """Pour chaque image: écart absolu entre l'image en greyscale et son fond local (flou gaussien sigma)."""
    ecarts = []
    for chemin in images:
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ecarts.append(np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma)))
    return ecarts

def boites_fond_local(ecart, k: float, aire_min: int):
    """Seuil à moyenne + k écarts-types. Une boite (score 1.0) par composante >= aire_min (px)."""
    masque = cv2.morphologyEx((ecart > ecart.mean() + k * ecart.std()).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return [(b, 1.0) for b in boites_depuis_masque(masque, aire_min)]

def baseline_fond_local(images, sigma: int, k: float, aire_min: int):
    """
    Écart au fond local (flou gaussien d'écart-type sigma), seuil à moyenne + k écarts-types,
    fermeture morphologique, une boîte par composante connexe d'au moins aire pixels.
    Renvoie la liste des boîtes de défauts trouvés pour chaque image (liste de listes).
    """
    return [boites_fond_local(ecart, k, aire_min) for ecart in ecarts_fond_local(images, sigma)]

def regler_ou_charger_baseline_localisation(images_val, regler: bool = False,
                                            cout_fausse_alerte: float = config.COUTS["fausse_alerte_tole"],
                                            cout_manque: float = config.COUTS["defaut_tole_manque"]
                                            ) -> dict:
    """
    Règle la référence réglée sans deep learning (fond local) 
    avec plusieurs configurations et retiens la meilleure sur la validation (regler=True), 
    ou charge la configuration fixée dans config. 
    """

    if regler:
        # toutes les combinaisons possibles de configurations pour la baseline et SVM
        grille = GRILLE_BASELINE_LOC
    else:
        # configuration fixée (listes à un élément unique, juste pour ne pas dupliquer le code dans la boucle)
        grille = {"flou_gaussien": [PARAMS["flou_gaussien"]], 
                           "k": [PARAMS["seuil_k_baseline"]], 
                           "aire_min": [PARAMS["aire_minimale"]]}

    # vraies boites lues 1 seule fois (lire_annotations ouvre l'image à chaque appel)
    boites_verites = [list(tp.lire_annotations(chemin)[0]) for chemin in images_val]

    lignes = []
    meilleur = None

    # Tester chaque configuration de flou gaussien, k, aire_min pour retenir la meilleure sur la validation
    for sigma in grille["flou_gaussien"]:
        ecarts = ecarts_fond_local(images_val, sigma)
        meilleur_sigma = None

        for k, aire in it.product(grille["k"], grille["aire_min"]):
            boites = [boites_fond_local(ecart, k, aire) for ecart in ecarts]
            resume = resume_resultats(comptage_cout_total(boites, boites_verites, cout_manque, cout_fausse_alerte)) # score sur la validation en coût
            reglage = {"flou_gaussien": sigma, "k": k, "aire_min" : aire}
            lignes.append({**reglage, **resume})

            if meilleur is None or resume["cout"] < meilleur["cout"]:
                meilleur = {"reglage": reglage, "boites": boites, **resume}

            if meilleur_sigma is None or resume["cout"] < meilleur_sigma["cout"]:
                meilleur_sigma = {"k": k, "aire_min" : aire, **resume}
        
        print(f"  sigma {sigma} : meilleur coût validation {meilleur_sigma["cout"]}€ "
              f"(k = {meilleur_sigma["k"]}, aire_min = {meilleur_sigma["aire_min"]} px, "
              f"rappel {meilleur_sigma['rappel']:.3f}, precision {meilleur_sigma["precision"]:.3f})"
            )

    print(f"{len(lignes)} configurations testées.")
    print(f"Référence retenue : {meilleur['reglage']} -> coût validation = {meilleur['cout']:.3f} | "
          f"F1 {meilleur["f1"]:.3f} | precision {meilleur["precision"]:.3f} | rappel {meilleur["rappel"]:.3f}")
    return {**meilleur, "grille": lignes}

##########################################################
# Comptage agrégé et métriques
##########################################################

def compter(images, predictions):
    """
    Additionne vrais positifs, fausses alertes et oublis sur une liste d'images (seuil d'IoU de config).
    images : chemins des images du jeu YOLO (lire_annotations lit les labels à côté) ;
    predictions : pour chaque image, liste de (boite, score).
    """
    total = [0, 0, 0]
    for chemin, boites_scores in zip(images, predictions):
        res = evaluer_detections(boites_scores, list(tp.lire_annotations(chemin)[0]))
        for k, cle in enumerate(("tp", "fp", "fn")):
            total[k] += res[cle]
    return total


def f1(c):
    """Renvoie le F1-score pour c contenant (TP, FP, FN)."""
    return 2 * c[0] / max(1, 2 * c[0] + c[1] + c[2]) # max pour éviter la division par 0


def precision(c):
    """Renvoie la précision pour c contenant (TP, FP, FN)."""
    return c[0] / max(1, c[0] + c[1]) # max pour éviter la division par 0

def rappel(c):
    """Renvoie le rappel pour c contenant (TP, FP, FN)."""
    return c[0] / max(1, c[0] + c[2]) # max pour éviter la division par 0

##########################################################
# Modèle DL : fine-tuning de YOLO
##########################################################

def tag_yolo() -> str:
    """
    Formattage du nom des poids YOLO enregistrés : découpage + réglages d'entraînement.
    Exemple : "yolov8n_tr60_va30_te100_g0_e20_416"
    """
    base = PARAMS["yolo_base"].removesuffix(".pt")
    return f"{base}_{tag_decoupage()}_e{PARAMS['yolo_epoques']}_{PARAMS['yolo_taille']}"


def chemin_poids_yolo():
    """Poids YOLO retenus, dans projet/modeles/."""
    return config.MODELES / f"inspection_{tag_yolo()}.pt"


def entrainer_yolo(config_yolo):
    """
    Fine-tune YOLO (pré-entraîné sur dataset COCO) sur le jeu NEU-DET, puis enregistre les poids dans modeles/.

    Pendant l'entraînement, ultralytics évalue chaque époque sur la partie "val" du config.yaml et garde
    les poids de la meilleure époque (best.pt) selon le score mAP@0.5:0.95 de la validation (critère par défaut d'ultralytics).
    
    Les fichiers de travail d'ultralytics (courbes, last.pt...) restent dans cache/yolo/.
    
    Renvoie le modèle chargé avec les poids retenus.
    """
    from ultralytics import YOLO

    tp.fixer_graine(config.GRAINE)
    modele = tp.charger_yolo(PARAMS["yolo_base"]) # poids COCO, téléchargés au premier appel

    print(f"Fine-tuning de YOLO ({PARAMS['yolo_epoques']} époques, {PARAMS['yolo_taille']} px)...")
    debut = time.perf_counter()
    modele.train(data=str(config_yolo),
                 epochs=PARAMS["yolo_epoques"],
                 imgsz=PARAMS["yolo_taille"],
                 batch=PARAMS["yolo_batch"],
                 seed=config.GRAINE,
                 deterministic=True,
                 workers=0, # pas de processus parallèles de chargement
                 amp=False,
                 plots=False,
                 project=str(config.CACHE / "yolo"), # fichiers d'ultralytics
                 name=tag_yolo(),
                 exist_ok=True,
                 verbose=False)
    print(f"Fine-tuning terminé en {(time.perf_counter() - debut) / 60:.1f} min")

    meilleur = modele.trainer.save_dir / "weights" / "best.pt" # best.pt copié dans modeles/
    poids = chemin_poids_yolo()
    shutil.copy(meilleur, poids)
    print(f"Poids enregistrés : {poids}")
    sauver_historique_yolo(modele.trainer.save_dir / "weights" / "last.pt") # pour restituer la courbe d'entraînement complète
    return YOLO(str(poids))

def chemin_historique_yolo():
    """Chemin de l'historique d'entraînement enregistré à côté des poids dans `modeles/`"""
    return config.MODELES / f"inspection_{tag_yolo()}_historique.csv"

def sauver_historique_yolo(last_pt):
    """
    Enregistre l'historique complet de l'entraînement (pertes et mAP par époque) 
    en .csv dans `modeles/`, lu dans last.pt.
    La courbe d'entraînement dans la génération des sorties pourra se faire sans le cache d'ultralytics, 
    directement en lisant ce fichier.
    """
    import torch
    import csv
    historique = torch.load(last_pt, map_location="cpu", weights_only=False)["train_results"]
    historique = {cle.strip(): valeurs for cle, valeurs in historique.items()}
    chemin = chemin_historique_yolo()
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(historique.keys())
        writer.writerows(zip(*historique.values())) # une ligne par époque
    print(f"Historique d'entraînement enregistré : {chemin}")

def entrainer_ou_charger_yolo(config_yolo, reentrainer: bool = False):
    """
    Recharge les poids YOLO enregistrés pour ce split et ces réglages s'ils existent déjà,
    sinon (ou avec reentrainer=True) refait le fine-tuning.
    """
    from ultralytics import YOLO

    poids = chemin_poids_yolo()
    if poids.exists() and not reentrainer:
        print(f"Poids YOLO rechargés : {poids}")
        return YOLO(str(poids))
    return entrainer_yolo(config_yolo)


def predire_yolo(modele, images):
    """
    Boîtes prédites par YOLO pour chaque image, au même format que la baseline : liste de (boite, score).

    On garde toutes les boîtes au-dessus d'un seuil de confiance très bas (yolo_conf_min) : le seuil
    retenu se choisit ensuite sur la validation, en filtrant ces listes, sans refaire les prédictions.
    NMS agnostique : deux boîtes de classes différentes sur le même défaut ne comptent pas deux fois,
    car le comptage (compter) ignore le type de défaut, comme pour la baseline.
    """
    sorties = tp.predictions_yolo(modele, 
                                  images,
                                  conf=PARAMS["yolo_conf_min"],
                                  taille=PARAMS["yolo_taille"],
                                  agnostique=True
                                )
    return [[(boite, float(score)) for boite, score in zip(boites, scores)]
            for boites, scores, _classes in sorties]


def filtrer_confiance(predictions, seuil_confiance: float):
    """Ne garde pour chaque image que les boîtes dont le score >= seuil_confiance."""
    return [[(b, s) for b, s in boites_scores if s >= seuil_confiance] for boites_scores in predictions]

def ap_yolo(modele, config_yolo, partie: str) -> dict:
    """
    Donne les AP par classe calculés par ultralytics sur la partie donnée du config.yaml ("val" ou "test").
    Renvoie un dictionnaire donnant :
    - la liste des AP ("par classe"), chaque élément = un dictionnaire avec "classe", AP@0.5 "ap_50" et AP@0.5:0.95 "ap50_95", 
    - mAP@0.50 ("map50") et mAP@0.5:0.95 "map50_95"
    """
    # AP par type de défaut, sur la partie (val ou test) donnée, du config.yaml
    r = modele.val(data=str(config_yolo),
                   split=partie,
                   imgsz=PARAMS["yolo_taille"],
                   batch=PARAMS["yolo_batch"],
                   workers=0,
                   plots=False,
                   verbose=False,
                   project=str(config.CACHE / "yolo"),
                   name=f"{tag_yolo()}_{partie}",
                   exist_ok=True)
    
    par_classe = []
    for k, c in enumerate(r.box.ap_class_index):
        par_classe.append({"classe": tp.NEU_CLASSES[int(c)],
                           "ap50": round(float(r.box.ap50[k]), 3),
                           "ap50_95": round(float(r.box.ap[k]), 3)})
        print(f"  {tp.NEU_CLASSES[int(c)]:<16} AP@0.5 = {r.box.ap50[k]:.3f} | AP@0.5:0.95 = {r.box.ap[k]:.3f}")

    print(f"  {'toutes classes':<16} mAP@0.5 = {r.box.map50:.3f} | mAP@0.5:0.95 = {r.box.map:.3f}")
    return {"par_classe": par_classe,
            "map50": round(float(r.box.map50), 3),
            "map50_95": round(float(r.box.map), 3)
           }

def resultats_validation_yolo(modele, config_yolo, images_val, seuils_confiance=None) -> dict:
    """
    Résultats du modèle YOLO sur la validation.

    2 mesures :
    - les AP par type de défaut d'ultralytics (AP@0.5 et AP@0.5:0.95)
    - précision, rappel et F1 en comptant les boîtes comme pour la baseline (seuil d'IoU de config),
      pour chaque seuil de confiance : c'est la courbe sur laquelle choisir_seuil fixera le seuil retenu.

    Renvoie un dictionnaire avec "par_classe", "map50", "map50_95", "courbe" (une ligne par seuil)
    et "predictions_val" (les boîtes prédites, à réutiliser pour le choix du seuil).

    Paramètres:
    - modele: le modèle YOLO
    - config_yolo: chemin du config.yaml du dataset YOLO utilisé
    - images_val: images des défauts set de validation
    - seuils_confiance: (optionnel) liste des seuils à tester pour filtrer les sorties 
                        brutes du modèle (on ne garde que les boîtes avec score > seuil)
    """
    # AP par classe sur val du config.yml
    ap = ap_yolo(modele, config_yolo, "val")

    # comptage des boîtes (même règle que la baseline) pour plusieurs seuils de confiance
    if seuils_confiance is None:
        seuils_confiance = [round(0.05 * k, 2) for k in range(1, 20)] # 0.05, ..., 0.95
    predictions_val = predire_yolo(modele, images_val)

    courbe = []
    for seuil in seuils_confiance:
        c = compter(images_val, filtrer_confiance(predictions_val, seuil))
        courbe.append({"seuil_confiance": seuil, 
                       "tp": c[0], "fp": c[1], "fn": c[2],
                       "precision": round(precision(c), 3),
                       "rappel": round(rappel(c), 3),
                       "f1": round(f1(c), 3)})

    print(f"  Comptage des boîtes (IoU >= {PARAMS['seuil_iou']}) selon le seuil de confiance :")
    for ligne in courbe[::3]: # 1 ligne sur 3 pour rester lisible, + de détail dans courbe
        print(f"    confiance {ligne['seuil_confiance']:.2f} : précision {ligne['precision']:.3f} | "
              f"rappel {ligne['rappel']:.3f} | F1 {ligne['f1']:.3f} ({ligne['fp']} fausses alertes, {ligne['fn']} défauts manqués)")

    return {**ap, "courbe": courbe, "predictions_val": predictions_val}

##########################################################
# Seuil de décision issu des coûts (sur la validation)
##########################################################

def comptage_cout_total(predictions, verites,
                        cout_manque: float = config.COUTS["defaut_tole_manque"],
                        cout_fausse_alerte: float = config.COUTS["fausse_alerte_tole"]) -> float:
    """
    Coût total du système calculé comme :
        (fausses alertes * coût d'une vérification inutile) + (tôles ayant au moins 1 défaut non détecté * coût d'envoyer une tôle défectueuse)

    (voir `projet/NOTES.md` pour plus de détail sur le comptage)

    Sert à choisir le seuil de YOLO, et doit servir de critère à la grille de la baseline :
    les deux méthodes sont ainsi réglées sur le même critère.

    Renvoie un dictionnaire contenant, pour le jeu de validation entier :
    - le coût total calculé pour le système donné
    - le nombre total de fausses alertes = faux positifs (défauts)
    - le nombre total de tôles défectueuses non détectées (faux négatifs au niveau tôle)
    - le nombre total de faux négatifs (au niveau défaut)
    - le nombre total de défauts détectés
    """

    defauts_detectes, fausses_alertes, defauts_manques, toles_manquees = 0, 0, 0, 0

    for boites_scores, boites_vraies in zip(predictions, verites):
        res = evaluer_detections(boites_scores, boites_vraies)
        fausses_alertes += res["fp"] # chaque zone saine faussement détectée comme défaut coûte
        if res["tp"] == 0 and res["fn"] > 0: # aucun défaut déjà détecté mais des défauts non détectés
            toles_manquees += 1 # la tôle défectueuse passe le contrôle
        defauts_detectes += res["tp"]
        defauts_manques += res["fn"]

    return {"cout_total": cout_fausse_alerte * fausses_alertes + cout_manque * toles_manquees,
            "fausses_alertes": fausses_alertes,
            "defauts_manques": defauts_manques,
            "toles_manquees": toles_manquees,
            "defauts_detectes": defauts_detectes
           }

def resume_resultats(comptage: dict):
    """Renvoie le comptage résumé en un dictionnaire : 
    - coût total : 'cout', 
    - défauts vrais positifs : 'tp', 
    - défauts faux positifs : 'fp'
    - nombre de tôles défectueuses manquées : 'tole_manquees'
    - précision du système : 'precision'
    - rappel du système : 'rappel'
    - F1 du système : 'f1'
    """
    tp_fp_fn = (comptage["defauts_detectes"], comptage["fausses_alertes"], comptage["defauts_manques"])
    return {"cout": comptage["cout_total"],
            "tp": tp_fp_fn[0], 
            "fp": tp_fp_fn[1], 
            "fn": tp_fp_fn[2],
            "toles_manquees": comptage["toles_manquees"],
            "precision": round(precision(tp_fp_fn), 3),
            "rappel": round(rappel(tp_fp_fn), 3),
            "f1": round(f1(tp_fp_fn), 3)     
           }

def choisir_seuil(images_val, predictions_val, 
                  cout_fausse_alerte: float = config.COUTS["fausse_alerte_tole"], 
                  cout_manque: float = config.COUTS["defaut_tole_manque"], 
                  seuils=None) -> dict:
    """
    Choisit, sur la validation, le seuil de confiance de YOLO qui minimise le coût total.

    images_val : chemins des images de validation du jeu YOLO (les boîtes de vérité sont lues à côté) ;
    predictions_val : boîtes prédites avec un seuil très bas (predire_yolo ou resultats_validation_yolo),
    filtrées ici pour chaque seuil candidat, sans refaire les prédictions.
    Le comptage suit la même règle que pour la baseline (evaluer_detections, seuil d'IoU de config).

    Le seuil retenu ne dépend que du rapport cout_manque / cout_fausse_alerte : multiplier les deux
    coûts par le même nombre ne le change pas. En cas d'égalité de coût, on garde le seuil le plus bas
    (celui qui manque le moins de défauts, l'erreur la plus chère).

    Renvoie un dictionnaire avec le seuil retenu, son coût, son comptage, et la courbe complète
    (une ligne par seuil candidat, à sauvegarder pour la figure coût / seuil du rapport).
    """

    if seuils is None:
        seuils = [round(0.05 * k, 2) for k in range(1, 20)] # seuils par défaut à tester, grille de 0.05 en 0.05

    # vraies boîtes lues une seule fois (lire_annotations ouvre l'image à chaque appel)
    verites = [list(tp.lire_annotations(chemin)[0]) for chemin in images_val]

    courbe = []
    meilleur = None
    for seuil in sorted(seuils): # ordre croissant : en cas d'égalité, le seuil le plus bas reste retenu
        predictions = filtrer_confiance(predictions_val, seuil)
        comptage = comptage_cout_total(predictions, verites, cout_manque, cout_fausse_alerte)
        ligne = {"seuil_confiance": seuil,**resume_resultats(comptage)}
        courbe.append(ligne)
        if meilleur is None or comptage["cout_total"] < meilleur["cout"]:
            meilleur = ligne

    print(f"Seuil de confiance retenu sur la validation : {meilleur['seuil_confiance']:.2f}\n"
          f"(coûts : tôle défectueuse manquée {cout_manque}€, fausse alerte {cout_fausse_alerte}€)\n"
          f"> Coût total du seuil retenu : {meilleur['cout']:.0f}€\n"
          f"> {meilleur['fp']} fausses alertes (faux positifs), {meilleur['toles_manquees']} tôles défectueuses manquées ({meilleur['fn']} défauts manqués)\n"
          f"> Précision {meilleur['precision']:.3f} | Rappel {meilleur['rappel']:.3f} | F1 {meilleur['f1']}")

    return {**meilleur, "cout_manque": cout_manque, "cout_fausse_alerte": cout_fausse_alerte, "courbe": courbe}

##########################################################
# Test
##########################################################

def evaluer_localisation(images_test, 
                         reglage_baseline: dict, 
                         modele_yolo, 
                         seuil_confiance: float,
                         cout_fausse_alerte: float = config.COUTS["fausse_alerte_tole"],
                         cout_manque: float = config.COUTS["defaut_tole_manque"],
                         config_yolo=None) -> dict:
    """
    Evaluation finale sur le test effectué une fois que tous les choix sont figés sur la validation.
    
    Paramètres principaux :
    - 'reglage_baseline' : le réglage retenu par `regler_ou_charger_baseline_localisation()` (clé "reglage")
    - 'modele_yolo' et 'seuil_confiance' : le modèle chargé et le seuil de décision retenu par `choisir_seuil()`
    - 'config_yolo' : si donné -> ajoute les mAP d'ultralytics de YOLO sur le test

    Renvoie un dictionnaire avec :
    - 'baseline', 'yolo' : résumés du comptage (resume_resultats)
    - 'ap_test' : mAP d'ultralytics sur le test (None sans config_yolo)
    - 'prediction', 'verites' : boîtes prédites pour chaque image de test et vraies boîtes (pour l'analyse des échecs)
    - 'cout_manque', 'cout_fausse_alerte' : les coûts utilisés
    """

    # vraies boîtes lues une seule fois (lire_annotations ouvre l'image à chaque appel)
    verites = [list(tp.lire_annotations(chemin)[0]) for chemin in images_test]
    
    # Baseline avec le réglage retenu sur la validation
    predictions_baseline = baseline_fond_local(images_test,
                                               sigma=reglage_baseline["flou_gaussien"],
                                               k=reglage_baseline["k"],
                                               aire_min=reglage_baseline["aire_min"])

    # YOLO filtré au seuil de confiance retenu sur la validation
    predictions_yolo = filtrer_confiance(predire_yolo(modele_yolo, images_test), seuil_confiance)

    ap_test = None
    if config_yolo is not None:
        print("AP de YOLO sur le test :")
        ap_test = ap_yolo(modele_yolo, config_yolo, "test")

    # même comptage et mêmes coûts pour les deux méthodes
    return {"baseline": resume_resultats(comptage_cout_total(predictions_baseline, verites, cout_manque, cout_fausse_alerte)),
            "yolo": resume_resultats(comptage_cout_total(predictions_yolo, verites, cout_manque, cout_fausse_alerte)),
            "ap_test": ap_test,
            "predictions" : {"baseline" : predictions_baseline, "yolo" : predictions_yolo},
            "verites" : verites,
            "cout_manque" : cout_manque,
            "cout_fausse_alerte" : cout_fausse_alerte
           }