"""
Sorties de la partie inspection : tableaux .csv, figures .png.
Toutes les fonctions ici ne font que restituer les résultats calculés 
dans le dossier `projet/sorties/inspection/`.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # pour produire des figures stockées sur le disque (.png) au lieu de produire des fenêtres pop up
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

import config
import tp_utils as tp
from .localisation import (chemin_historique_yolo, comptage_cout_total, resume_resultats)

PARAMS = config.INSPECTION

SORTIES_INSPECTION = config.SORTIES / "inspection"
SORTIES_CLASSIF = SORTIES_INSPECTION / "classification"
SORTIES_LOC = SORTIES_INSPECTION / "localisation"

##########################################################
# utils communs
##########################################################

def ecrire_csv(lignes: list[dict], chemin) -> Path:
    """Écrit une liste de dictionnaires (mêmes clés) en CSV, une ligne par dictionnaire."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0]))
        writer.writeheader()
        writer.writerows(lignes)
    print(f"Tableau sauvegardé : {chemin}")
    return chemin


def sauver_figure(fig, chemin) -> Path:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardée : {chemin}")
    return chemin

def preparer_case(ax):
    """
    Case d'image (dans les graphiques de matplotlib) sans graduations ni bords.
    Le label d'axe y reste affichable pour titrer la ligne.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for bord in ax.spines.values():
        bord.set_visible(False)

def choisir_indices(indices, n: int, rng, confiance=None):
    """
    Choisit au plus n indices parmi `indices`, par une règle fixe (donc la figure est reproductible) :
    - avec confiance : les n plus confiants (pour les erreurs : les plus dangereuses, celles dont le modèle est sûr) ;
    - sans confiance : tirage aléatoire avec la graine (exemples représentatifs, pas choisis à la main).
    """
    indices = np.asarray(indices)
    if len(indices) <= n:
        return indices
    if confiance is not None:
        return indices[np.argsort(-confiance[indices], kind="stable")[:n]]
    return np.sort(rng.choice(indices, size=n, replace=False))


##########################################################
# CLASSIFICATION
##########################################################

def nom_baseline(reglage: dict) -> str:
    """Format du nom de la baseline avec ses paramètres, ex. "HOG+LBP+SVM (taille=128, ppc=32, C=10, gamma=scale)"."""
    return (f"HOG+LBP+SVM (taille={reglage['taille']}, ppc={reglage['pixels_par_cellule']}, "
            f"C={reglage['C']}, gamma={reglage['gamma']})")


def nom_dl(k: int) -> str:
    """Format du nom du modèle de DL avec la couche où le classifieur est placé, ex. "EfficientNet-b0 features[:7] + LogReg"."""
    return f"EfficientNet-b0 features[:{k}] + LogReg"

def afficher_tableau(lignes: list[dict], titre: str):
    """Affiche le tableau comparatif de classification"""
    print(f"\n{titre}")
    print(f"  {'méthode':<55} {'accuracy':>8} {'dimension':>9} {'ms/image':>9}")
    for l in lignes:
        print(f"  {l['methode']:<55} {l['accuracy']:>8.3f} {l['dimension']:>9} {l['ms_par_image']:>9.1f}")

### Matrice de confusion ###

def matrice_confusion_classif(y_pred, y_verites, modele: str, ax=None, normaliser: bool = True):
    """
    Dessine la matrice de confusion, normalisée par ligne (= rappel) ou en effectifs.
    Si ax est fourni, dessine dedans, sinon crée sa propre figure.
    Renvoie la figure utilisée (fig).

    Paramètres :
    
    y_pred, y_verites : prédictions et vraies étiquettes (entiers ou noms de classes).
    modele : nom du modèle dont les prédictions sont analysées
    normaliser : True -> proportions par ligne (rappel de chaque classe) ;
                 False -> effectifs (nombre d'images dans chaque case)
    """

    # calcul de la matrice (lignes = vraies classes, colonnes = classes prédites)
    cm = confusion_matrix(y_verites, y_pred, labels=range(len(tp.NEU_CLASSES)),
                          normalize="true" if normaliser else None)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))
    else:
        fig = ax.figure
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=tp.NEU_CLASSES)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f" if normaliser else "d", colorbar=True,
              xticks_rotation=45)
    # étiquettes inclinées, ancrées par leur fin sous la colonne : les noms longs ne se chevauchent plus
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.set_title(f"Matrice de confusion ({'normalisée par ligne' if normaliser else 'effectifs'}) : {modele}")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")

    return fig


def produire_matrices_classif(y_pred_baseline, y_pred_dl, y_test, chemin=None,
                              titres=("Baseline SVM", "Modèle DL"), normaliser: bool = True):
    """
    Produit la figure unifiée des deux matrices de confusion côte à côte
    pour la baseline et le modèle de deep learning.
    chemin : fichier .png écrit (par défaut dans sorties/inspection/classification/).
    titres : noms affichés au-dessus des deux matrices (baseline, DL).
    normaliser : True -> proportions par ligne (rappel) ; False -> effectifs.
    """
    if chemin is None:
        chemin = SORTIES_CLASSIF / "matrices_confusion_classification.png"

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    matrice_confusion_classif(y_pred_baseline, y_test, titres[0], ax=axes[0], normaliser=normaliser)
    matrice_confusion_classif(y_pred_dl, y_test, titres[1], ax=axes[1], normaliser=normaliser)

    fig.tight_layout()
    return sauver_figure(fig, chemin)

### Exemples des cas de réussites/échecs ###

def exemples_classification(ds_test, y_test, y_pred_baseline, y_pred_dl, y_proba_dl=None, n: int = 8):
    """
    Figure exemples_classification.png, cinq lignes de n images du test :
    1. baseline : bonnes classifications ;   2. baseline : erreurs ;
    3. DL : bonnes classifications ;         4. DL : erreurs ;
    5. désaccords : la baseline et le DL prédisent des classes différentes (les deux étiquettes affichées).

    Choix des images (règle fixe, voir choisir_indices) : bonnes classifications et désaccords tirés
    au hasard avec la graine ; erreurs du DL = les plus confiantes si y_proba_dl est donné.
    La baseline (SVC sans probabilités) n'a pas de confiance : ses erreurs sont tirées au hasard.

    Couleur des titres : vert = correct, rouge = erreur. Sur la ligne des désaccords :
    vert = le DL a raison, orange = la baseline a raison, rouge = les deux se trompent.
    Renvoie le chemin du fichier écrit.
    """
    rng = np.random.default_rng(config.GRAINE)
    y_test = np.asarray(y_test)
    y_pred_baseline = np.asarray(y_pred_baseline)
    y_pred_dl = np.asarray(y_pred_dl)
    conf_dl = None if y_proba_dl is None else np.asarray(y_proba_dl).max(axis=1)
    classes = tp.NEU_CLASSES

    # (titre de la ligne, indices choisis, fonction qui donne le titre et la couleur d'une image)
    lignes = []
    for court, y_pred, conf in (("Baseline", y_pred_baseline, None), ("DL", y_pred_dl, conf_dl)):
        bons = np.flatnonzero(y_pred == y_test)
        faux = np.flatnonzero(y_pred != y_test)

        def legende(i, y_pred=y_pred, conf=conf):
            texte = f"Vrai : {classes[y_test[i]]}\nPrédit : {classes[y_pred[i]]}"
            if conf is not None:
                texte += f"\nConf : {conf[i]:.0%}"
            return texte, ("green" if y_pred[i] == y_test[i] else "red")

        lignes.append((f"{court}\nbonnes ({len(bons)})", choisir_indices(bons, n, rng), legende))
        lignes.append((f"{court}\nerreurs ({len(faux)})", choisir_indices(faux, n, rng, conf), legende))

    desaccords = np.flatnonzero(y_pred_baseline != y_pred_dl)

    def legende_desaccord(i):
        texte = (f"Vrai : {classes[y_test[i]]}\nBaseline : {classes[y_pred_baseline[i]]}"
                 f"\nDL : {classes[y_pred_dl[i]]}")
        if y_pred_dl[i] == y_test[i]:
            return texte, "green"
        if y_pred_baseline[i] == y_test[i]:
            return texte, "darkorange"
        return texte, "red"

    lignes.append((f"Désaccords\n({len(desaccords)})", choisir_indices(desaccords, n, rng), legende_desaccord))

    # Dessin : une ligne par catégorie, n colonnes
    fig, axes = plt.subplots(len(lignes), n, figsize=(2.1 * n, 2.7 * len(lignes)), squeeze=False)
    for r, (titre_ligne, indices, legende) in enumerate(lignes):
        for c in range(n):
            ax = axes[r, c]
            preparer_case(ax)
            if c < len(indices):
                i = int(indices[c])
                ax.imshow(ds_test.image_brute(i))
                texte, couleur = legende(i)
                ax.set_title(texte, fontsize=7, color=couleur)
        axes[r, 0].set_ylabel(titre_ligne, fontsize=9, rotation=90) # titre de la ligne, à gauche

    fig.suptitle("Exemples de classification sur le test (entre parenthèses : nombre total d'images de la catégorie)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return sauver_figure(fig, SORTIES_CLASSIF / "exemples_classification.png")

### Rapports csv ###

def tableau_validation(baseline: dict, modele: dict) -> list[dict]:
    """
    Tableau validation : baseline retenue vs modèle de DL (accuracy, dimension de la représentation, ms/image).
    Écrit aussi la grille complète de la baseline (toutes les configurations essayées).

    Les ms/image de la validation viennent de la phase de réglage : extraction des descripteurs
    ou des embeddings sur train + val, sans la prédiction du classifieur. Le temps complet
    (extraction + prédiction) est mesuré sur le test.
    """
    reglage = baseline["reglage"]
    # la ligne de la grille correspondant au réglage retenu
    ligne_b = next(l for l in baseline["grille"]
                   if all(l[cle] == valeur for cle, valeur in reglage.items()))

    lignes = [{"methode": nom_baseline(reglage),
               "accuracy": ligne_b["accuracy_val"],
               "dimension": ligne_b["dimension"],
               "ms_par_image": ligne_b["ms_par_image"]},
              {"methode": nom_dl(modele["k"]),
               "accuracy": modele["grille"]["accuracy_val"],
               "dimension": modele["grille"]["dimension"],
               "ms_par_image": modele["grille"]["ms_par_image"]}]

    # Tableaux des différentes configurations de la baseline testées
    ecrire_csv(baseline["grille"], SORTIES_CLASSIF / "classif_grille_baseline.csv")

    # Tableau de la baseline retenue vs le modèle DL
    ecrire_csv(lignes, SORTIES_CLASSIF / "classif_validation.csv")
    afficher_tableau(lignes, "Classification sur la validation")

def sorties_test_classification(ds_test, y_test, 
                                baseline: dict, modele: dict, 
                                evaluation: dict,
                                n_exemples: int = 8) -> dict:
    """
    Toutes les sorties de test de la classification, à partir de evaluer_classification :
    classif_test.csv, classif_par_classe.csv, matrices de confusion, exemples_classification.png.

    Les ms/image incluent extraction + prédiction et dépendent de la machine (CPU / GPU).
    """
    y_test = np.asarray(y_test)
    b, dl = evaluation["baseline"], evaluation["dl"]

    lignes = [{"methode": nom_baseline(baseline["reglage"]),
               "accuracy": round(float(np.mean(b["y_pred"] == y_test)), 3),
               "dimension": int(b["dimension"]),
               "ms_par_image": round(b["ms_par_image"], 1)},
              {"methode": nom_dl(modele["k"]),
               "accuracy": round(float(np.mean(dl["y_pred"] == y_test)), 3),
               "dimension": int(dl["dimension"]),
               "ms_par_image": round(dl["ms_par_image"], 1)}]

    ecrire_csv(lignes, SORTIES_CLASSIF / "classif_test.csv")
    afficher_tableau(lignes, f"Classification sur le test ({len(y_test)} images)")

    classif_par_classe(y_test, {"baseline": b["y_pred"], "dl": dl["y_pred"]})
    produire_matrices_classif(b["y_pred"], dl["y_pred"], y_test,
                              chemin=SORTIES_CLASSIF / "matrices_confusion_classification.png")
    exemples_classification(ds_test, y_test, b["y_pred"], dl["y_pred"], dl["y_proba"], n=n_exemples)


def classif_par_classe(y_verites, predictions: dict, chemin=None) -> list[dict]:
    """
    CSV classif_par_classe.csv : précision, rappel et F1 par classe, une colonne par méthode.

    predictions : {nom court de la méthode: y_pred}, par exemple {"baseline": ..., "dl": ...}.
    """
    if chemin is None:
        chemin = SORTIES_CLASSIF / "classif_par_classe.csv"

    rapports = {nom: classification_report(y_verites, y_pred,
                                           labels=range(len(tp.NEU_CLASSES)),
                                           target_names=tp.NEU_CLASSES,
                                           output_dict=True, zero_division=0)
                for nom, y_pred in predictions.items()}

    lignes = []
    for classe in tp.NEU_CLASSES:
        ligne = {"classe": classe, "effectif": int(next(iter(rapports.values()))[classe]["support"])}
        for nom, rapport in rapports.items():
            ligne[f"precision_{nom}"] = round(rapport[classe]["precision"], 3)
            ligne[f"rappel_{nom}"] = round(rapport[classe]["recall"], 3)
            ligne[f"f1_{nom}"] = round(rapport[classe]["f1-score"], 3)
        lignes.append(ligne)

    ecrire_csv(lignes, chemin)

##########################################################
# LOCALISATION
##########################################################

def nom_baseline_loc(reglage: dict) -> str:
    """Format de nom de la baseline avec ses paramètres, ex. "Fond local (sigma=27, k=1.7, aire_min=210)"."""
    return f"Fond local (sigma={reglage['flou_gaussien']}, k={reglage['k']}, aire_min={reglage['aire_min']})"


def nom_yolo(seuil_confiance: float) -> str:
    """Format de nom de YOLO avec ses réglages, ex. "yolov8n fine-tuné (20 ép., 416 px, conf >= 0.35)"."""
    return (f"{PARAMS['yolo_base'].removesuffix('.pt')} fine-tuné ({PARAMS['yolo_epoques']} ép., "
            f"{PARAMS['yolo_taille']} px, conf >= {seuil_confiance:.2f})")


def ligne_tableau(methode: str, resume: dict, ap: dict | None = None) -> dict:
    """
    Une ligne du tableau comparatif à partir de resume_resultats (même colonnes en validation et en test).
    Les mAP ne concernent que YOLO : vides pour la baseline (toutes ses boîtes ont le score 1.0,
    pas de courbe précision / rappel donc pas d'AP).
    """
    return {"methode": methode,
            "precision": resume["precision"],
            "rappel": resume["rappel"],
            "f1": resume["f1"],
            "defauts_detectes": resume["tp"],
            "fausses_alertes": resume["fp"],
            "defauts_manques": resume["fn"],
            "toles_manquees": resume["toles_manquees"],
            "cout": resume["cout"],
            "map50": "" if ap is None else ap["map50"],
            "map50_95": "" if ap is None else ap["map50_95"]}

### Rapports csv ###

def afficher_tableau_loc(lignes: list[dict], titre: str):
    """Affiche le tableau comparatif de localisation dans le journal."""
    print(f"\n{titre}")
    print(f"  {'méthode':<50} {'préc.':>6} {'rappel':>6} {'F1':>6} {'fausses al.':>11} "
          f"{'oublis':>6} {'tôles manq.':>11} {'coût (€)':>9} {'mAP@0.5':>8}")
    for l in lignes:
        map50 = f"{l['map50']:.3f}" if l["map50"] != "" else "-"
        print(f"  {l['methode']:<50} {l['precision']:>6.3f} {l['rappel']:>6.3f} {l['f1']:>6.3f} "
              f"{l['fausses_alertes']:>11} {l['defauts_manques']:>6} {l['toles_manquees']:>11} "
              f"{l['cout']:>9.0f} {map50:>8}")


def tableau_validation_localisation(images_val, baseline: dict, resultats_val_yolo: dict, choix_seuil: dict) -> list[dict]:
    """
    loc_validation.csv : baseline réglée vs YOLO au seuil retenu, sur la validation, mêmes comptage et coûts
    (ceux utilisés par choisir_seuil).

    baseline : sortie de regler_ou_charger_baseline_localisation (boîtes de validation dans "boites") ;
    resultats_val_yolo : sortie de resultats_validation_yolo (mAP de validation) ;
    choix_seuil : sortie de choisir_seuil (comptage au seuil retenu).
    """
    verites = [list(tp.lire_annotations(chemin)[0]) for chemin in images_val]
    resume_baseline = resume_resultats(comptage_cout_total(baseline["boites"], verites,
                                                           choix_seuil["cout_manque"],
                                                           choix_seuil["cout_fausse_alerte"]))
    lignes = [ligne_tableau(nom_baseline_loc(baseline["reglage"]), resume_baseline),
              ligne_tableau(nom_yolo(choix_seuil["seuil_confiance"]), choix_seuil, resultats_val_yolo)]

    ecrire_csv(lignes, SORTIES_LOC / "loc_validation.csv")
    afficher_tableau_loc(lignes, f"Localisation sur la validation ({len(images_val)} images, IoU >= {PARAMS['seuil_iou']})")
    return lignes


def ap_validation_csv(resultats_val_yolo: dict):
    """yolo_ap_validation.csv : AP@0.5 et AP@0.5:0.95 par type de défaut, plus la ligne "toutes classes"."""
    lignes = resultats_val_yolo["par_classe"] + [{"classe": "mAP (toutes classes)",
                                                 "ap50": resultats_val_yolo["map50"],
                                                 "ap50_95": resultats_val_yolo["map50_95"]}]
    return ecrire_csv(lignes, SORTIES_LOC / "yolo_ap_validation.csv")


def sauvegarder_validation_localisation(images_val, baseline: dict, resultats_val_yolo: dict, choix_seuil: dict):
    """
    Toutes les sorties de validation : grille de la baseline, tableau comparatif, AP par classe,
    courbes d'entraînement, figure coût / seuil.
    """
    ecrire_csv(baseline["grille"], SORTIES_LOC / "loc_grille_baseline.csv")
    lignes = tableau_validation_localisation(images_val, baseline, resultats_val_yolo, choix_seuil)
    ap_validation_csv(resultats_val_yolo)
    courbes_entrainement_yolo()
    figure_cout_seuil(choix_seuil, cout_baseline_val=lignes[0]["cout"])


def sorties_test_localisation(images_test, reglage_baseline: dict, seuil_confiance: float, evaluation: dict,
                              n_exemples: int = 6) -> dict:
    """
    Toutes les sorties de test de la localisation, à partir de evaluer_localisation :
    loc_test.csv et loc_exemples.png.
    """
    ap_test = evaluation["ap_test"]
    lignes = [ligne_tableau(nom_baseline_loc(reglage_baseline), evaluation["baseline"]),
              ligne_tableau(nom_yolo(seuil_confiance), evaluation["yolo"], ap_test)]

    ecrire_csv(lignes, SORTIES_LOC / "loc_test.csv")
    afficher_tableau_loc(lignes, f"Localisation sur le test ({len(images_test)} images, IoU >= {PARAMS['seuil_iou']})")

    exemples_localisation(images_test, evaluation["verites"], evaluation["predictions"], n=n_exemples,
                          cout_fausse_alerte=evaluation["cout_fausse_alerte"],
                          cout_manque=evaluation["cout_manque"])


### Graphiques ###

def courbes_entrainement_yolo():
    """
    yolo_courbes_entrainement.png : pertes box et cls (train / val) et mAP de validation par époque.
    La ligne verticale marque l'époque retenue (best.pt) : meilleure mAP@0.5:0.95, critère d'ultralytics.

    L'historique est lu dans modeles/ (écrit par sauver_historique_yolo à l'entraînement).
    S'il manque (poids venus d'ailleurs), la figure n'est pas produite.
    """
    chemin_hist = chemin_historique_yolo()
    if not chemin_hist.exists():
        print(f"Historique d'entraînement absent ({chemin_hist}) : yolo_courbes_entrainement.png non produite "
              f"(relancer avec --reentrainer pour le créer).")
        return None

    with open(chemin_hist, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    h = {cle: np.array([float(l[cle]) for l in lignes]) for cle in lignes[0]}
    epoques = h["epoch"]
    meilleure = epoques[int(np.argmax(h["metrics/mAP50-95(B)"]))]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, perte, titre in ((axes[0], "box_loss", "Perte de boîte (CIoU)"),
                             (axes[1], "cls_loss", "Perte de classification")):
        ax.plot(epoques, h[f"train/{perte}"], label="train")
        ax.plot(epoques, h[f"val/{perte}"], label="validation")
        ax.set_title(titre)
    axes[2].plot(epoques, h["metrics/mAP50(B)"], label="mAP@0.5")
    axes[2].plot(epoques, h["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    axes[2].set_title("mAP sur la validation")
    for ax in axes:
        ax.axvline(meilleure, color="grey", linestyle="--", linewidth=1, label=f"époque retenue ({meilleure:.0f})")
        ax.set_xlabel("époque")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True)) # époques entières
        ax.legend(fontsize=8)
    fig.tight_layout()
    return sauver_figure(fig, SORTIES_LOC / "yolo_courbes_entrainement.png")


def figure_cout_seuil(choix_seuil: dict, cout_baseline_val: float | None = None):
    """
    loc_cout_seuil.png : coût total sur la validation selon le seuil de confiance de YOLO (axe de gauche),
    précision et rappel (axe de droite), seuil retenu marqué. Si cout_baseline_val est donné,
    le coût de la baseline sur la validation est tracé en référence (horizontale).
    """
    courbe = choix_seuil["courbe"]
    seuils = [l["seuil_confiance"] for l in courbe]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seuils, [l["cout"] for l in courbe], color="black", marker="o", markersize=3, label="coût YOLO")
    if cout_baseline_val is not None:
        ax.axhline(cout_baseline_val, color="darkorange", linestyle=":", label="coût baseline")
    ax.axvline(choix_seuil["seuil_confiance"], color="grey", linestyle="--",
               label=f"seuil retenu ({choix_seuil['seuil_confiance']:.2f})")
    ax.set_xlabel("seuil de confiance de YOLO")
    ax.set_ylabel("coût total sur la validation (€)")
    # axe à partir de 0 (sinon les écarts de coût paraissent plus grands), place en haut pour la légende
    cout_max = max([l["cout"] for l in courbe] + [cout_baseline_val or 0])
    ax.set_ylim(0, 1.35 * cout_max)

    ax2 = ax.twinx()
    ax2.plot(seuils, [l["precision"] for l in courbe], color="tab:blue", alpha=0.6, label="précision")
    ax2.plot(seuils, [l["rappel"] for l in courbe], color="tab:red", alpha=0.6, label="rappel")
    ax2.set_ylim(0, 1.35)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_ylabel("précision / rappel")

    poignees = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(poignees, [p.get_label() for p in poignees], fontsize=8, loc="upper center", ncol=3)
    ax.set_title(f"Choix du seuil (tôle manquée {choix_seuil['cout_manque']} €, "
                 f"fausse alerte {choix_seuil['cout_fausse_alerte']} €)")
    fig.tight_layout()
    return sauver_figure(fig, SORTIES_LOC / "loc_cout_seuil.png")


def dessiner_localisation(ax, chemin, boites_vraies, boites_scores, titre, couleur_titre):
    """Une image avec les vraies boîtes (vert, trait plein) et les boîtes prédites (rouge, pointillés, score)."""
    ax.imshow(tp.lire_image_rgb(chemin))
    for x1, y1, x2, y2 in boites_vraies:
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=1.5))
    for (x1, y1, x2, y2), score in boites_scores:
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red",
                                       linewidth=1.2, linestyle="--"))
        if score < 1.0: # la baseline a toujours 1.0 : pas de score à afficher
            ax.text(x1, y1, f"{score:.2f}", color="red", fontsize=6, va="bottom")
    ax.set_title(titre, fontsize=7, color=couleur_titre)


def exemples_localisation(images, verites, predictions: dict, n: int = 6,
                          cout_fausse_alerte: float = config.COUTS["fausse_alerte_tole"],
                          cout_manque: float = config.COUTS["defaut_tole_manque"]):
    """
    loc_exemples.png : pour chaque méthode, une ligne de bonnes localisations et une ligne de mauvaises.
    Vraies boîtes NEU en vert, boîtes prédites en rouge (pointillés).

    Choix des images par une règle fixe (figure reproductible, pas de choix à la main) :
    - bonnes : images sans aucune erreur (aucune fausse alerte, aucun défaut manqué), tirées au hasard avec la graine ;
    - mauvaises : les n images les plus coûteuses (coût de l'image avec les coûts donnés),
      à coût égal celles qui ont le plus d'erreurs.
    Titre de chaque image : type de défaut, fausses alertes, défauts manqués, coût (rouge si la tôle est manquée).

    images : chemins du test ; verites : vraies boîtes par image ;
    predictions : {"baseline": [...], "yolo": [...]}, listes de (boite, score) par image.
    """
    rng = np.random.default_rng(config.GRAINE)
    classes = [tp.lire_annotations(chemin)[1] for chemin in images]

    lignes = []
    for nom, preds in predictions.items():
        bilans = [comptage_cout_total([p], [v], cout_manque, cout_fausse_alerte) for p, v in zip(preds, verites)]
        erreurs = np.array([b["fausses_alertes"] + b["defauts_manques"] for b in bilans])
        couts = np.array([b["cout_total"] for b in bilans])

        parfaites = np.flatnonzero(erreurs == 0)
        if len(parfaites) > n:
            parfaites = np.sort(rng.choice(parfaites, size=n, replace=False))
        fautives = np.flatnonzero(erreurs > 0)
        fautives = fautives[np.lexsort((-erreurs[fautives], -couts[fautives]))][:n] # coût, puis nb d'erreurs

        lignes.append((f"{nom}\nbonnes ({int(np.sum(erreurs == 0))})", parfaites, preds, bilans))
        lignes.append((f"{nom}\nmauvaises ({int(np.sum(erreurs > 0))})", fautives, preds, bilans))

    fig, axes = plt.subplots(len(lignes), n, figsize=(2.3 * n, 2.8 * len(lignes)), squeeze=False)
    for r, (titre_ligne, indices, preds, bilans) in enumerate(lignes):
        for c in range(n):
            ax = axes[r, c]
            preparer_case(ax)
            if c < len(indices):
                i = int(indices[c])
                b = bilans[i]
                types = ", ".join(sorted({tp.NEU_CLASSES[int(k)] for k in classes[i]}))
                titre = (f"{types}\nfausses al. {b['fausses_alertes']} | oublis {b['defauts_manques']}"
                         f"\ncoût {b['cout_total']:.0f} €" + (" (tôle manquée)" if b["toles_manquees"] else ""))
                couleur = "red" if b["toles_manquees"] else ("green" if b["cout_total"] == 0 else "darkorange")
                dessiner_localisation(ax, images[i], verites[i], preds[i], titre, couleur)
        axes[r, 0].set_ylabel(titre_ligne, fontsize=9)

    fig.suptitle("Localisation sur le test : vérité NEU en vert, prédictions en rouge "
                 "(entre parenthèses : nombre total d'images de la catégorie)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return sauver_figure(fig, SORTIES_LOC / "loc_exemples.png")