# Projet Usine 4.0

Projet pour le cours d'Application au Deep Learning (Module ING3 option IA, CY Tech).

> Rappel de la mission : concevoir, évaluer et analyser un système d'inspection de tôles en acier et un système de surveillance de pompes d'une usine 4.0. Le projet s'organise en 3 parties :
> 1. Inspection des tôles : reconnaître le type d'un défaut et le localiser sur la tôle (dataset NEU-DET)
> 2. Défauts rares : traiter la détection d'un type de défaut dont on n'a qu'une quinzaine d'images pour l'entraînement : qu'est ce que le système perd sur ce défaut ? Quelles solutions pour le traiter ?
> 3. Maintenance des pompes (séries temporelles) : détecter des anomalies de fonctionnement d'une pompe à partir de ses capteurs (dataset SKAB). Cette partie ne concerne pas les tôles : c'est un second besoin de la même usine.

## Installation du dépôt

### Prérequis
- uv 0.13.3+
- Python 3.12.3+
- Dataset NEU-DET (défauts de surface d'acier) **téléchargé et décompressé au préalable** dans le dossier `/donnees/NEU/` (lien du Dataset utilisé : https://www.kaggle.com/datasets/zy12345/neudet)
- Le dataset SKAB est téléchargé automatiquement au premier lancement de la partie pompes.

### Installation
```
git clone https://github.com/soufianefikri/Applications_DL_Projet.git
cd Applications_DL_Projet
uv sync
```

## Organisation du dépôt
- Les TDs du cours se trouvent dans nos dossiers respectifs `prenom_nom/`
- Tout ce qui est relié au projet se trouve dans `projet/` :

| Élément | Contenu |
|---|---|
| `run.py` | **Point d'entrée** : lance une, plusieurs ou toutes les parties (voir [Lancement](#lancement)). |
| `config.py` | Configuration unique : chemins, graine, découpages des données, hyperparamètres retenus, réglages figés et hypothèses de coût. Tout choix qui change un résultat est ici. |
| `inspection/`, `rares/`, `pompes/` | Une partie par dossier. Chaque dossier a un `pipeline.py` qui enchaîne les étapes de la partie et un `sorties.py` qui écrit ses tableaux et figures ; les autres fichiers contiennent le code propre à la partie. Les parties sont indépendantes : aucune ne lit les sorties d'une autre. |
| `NOTES.md` | Hypothèses et choix de chaque partie, justifiés (coûts, découpages, réglages, etc.). |
| `SUJET.md` | Sujet du projet : besoin de l'usine, mission, attendus, notation. |
| `sorties/` | Résultats générés (non versionnés), un sous-dossier par partie : `sorties/inspection/`, `sorties/rares/`, `sorties/pompes/`. |
| `modeles/`, `cache/` | Poids des modèles entraînés et résultats des calculs longs (embeddings, descripteurs), réutilisés d'un lancement à l'autre (non versionnés). |

## Lancement

`run.py` est le point d'accès principal. Depuis la racine du dépôt :

```
uv run python projet/run.py                                  # toutes les parties
uv run python projet/run.py --parties rares                  # une seule partie
uv run python projet/run.py --parties inspection pompes      # plusieurs parties
uv run python projet/run.py --reentrainer                    # refaire les entraînements
uv run python projet/run.py --regler                         # refaire les réglages des baselines
uv run python projet/run.py --regler --reentrainer           # tout refaire de zéro
```

| Paramètre | Effet |
|---|---|
| `--parties` | Parties à lancer parmi `inspection`, `rares`, `pompes` (toutes par défaut). |
| `--reentrainer` | Refait les entraînements et les calculs mis en cache, même si les poids et le cache existent. |
| `--regler` | Refait la recherche en grille des baselines sur la validation, au lieu de lire le réglage figé dans `config.py`. |

Sans ces options, chaque partie recharge les poids et les calculs déjà présents dans `projet/modeles/` et `projet/cache/` (et les recalcule s'ils manquent), et les baselines utilisent le réglage figé dans `config.py`. Avec `--regler --reentrainer`, tout est refait à zéro.

**Lancer une partie seule (debug)** : depuis `projet/`, chaque `pipeline.py` se lance comme un module.

```
cd projet

# Toute la partie individuelle
# équivalent à uv run run.py --parties <nom> [--regler] [--reentrainer]
uv run python -m inspection.pipeline [--regler] [--reentrainer] 
uv run python -m pompes.pipeline [--regler] [--reentrainer]
uv run python -m rares.pipeline                                 # sans option pour celle-ci

# Pour voir les étapes individuelles (cla-baseline, loc-yolo, loc-seuil...)
uv run python -m inspection.pipeline --help
```

## Partie 1 : inspection des tôles (NEU-DET)

Hypothèses et choix : [`projet/NOTES.md`](projet/NOTES.md), section « Partie inspection ».

**Démarche** (60 images d'entraînement, 30 de validation et 100 de test par type de défaut) :
1. **Classification du type de défaut**
   - Baseline : descripteurs HOG + LBP, puis SVM, réglés en grille sur la validation.
   - DL : EfficientNet-B0 pré-entraîné, tronqué à `features[:7]`, puis régression logistique sur ses embeddings.
   - Comparaison sur la validation, puis mesure unique sur le test.
2. **Localisation des défauts**
   - Baseline : écart au fond local (flou gaussien, seuil en écarts-types, aire minimale), réglée en grille sur la validation.
   - DL : YOLOv8n fine-tuné (20 époques, images en 416 px).
   - Une boîte est juste si son IoU avec la vérité dépasse 0,3.
   - Le seuil de confiance de YOLO est choisi en minimisant le coût sur la validation (tôle défectueuse manquée : 100 €, fausse alerte : 10 €), puis les deux méthodes sont mesurées sur le test.

**Sorties** dans `projet/sorties/inspection/` :

| Fichier | Contenu |
|---|---|
| `classification/classif_grille_baseline.csv` | Configurations de la baseline testées : accuracy de validation, dimension, temps par image. |
| `classification/classif_validation.csv` | Baseline contre DL sur la validation : accuracy, dimension, ms/image. |
| `classification/classif_test.csv` | Même comparaison sur le test. |
| `classification/classif_par_classe.csv` | Précision, rappel et F1 par type de défaut sur le test, pour chaque méthode. |
| `classification/matrices_confusion_classification.png` | Matrices de confusion baseline et DL côte à côte (test, normalisées par ligne). |
| `classification/exemples_classification.png` | Exemples du test : réussites et erreurs de chaque méthode, désaccords entre les deux. |
| `localisation/loc_grille_baseline.csv` | Configurations de la baseline testées, avec leur coût et leur comptage (vrais positifs, fausses alertes, défauts manqués). |
| `localisation/yolo_ap_validation.csv` | AP@0.5 et AP@0.5:0.95 de YOLO par type de défaut (validation). |
| `localisation/yolo_courbes_entrainement.png` | Pertes et mAP de validation de YOLO par époque. |
| `localisation/loc_cout_seuil.png` | Coût sur la validation selon le seuil de confiance de YOLO. |
| `localisation/loc_validation.csv` | Baseline contre YOLO au seuil retenu (validation) : précision, rappel, F1, comptage, coût, mAP. |
| `localisation/loc_test.csv` | Même comparaison sur le test. |
| `localisation/loc_exemples.png` | Bonnes et mauvaises localisations de chaque méthode sur le test. |

## Partie 2 : défauts rares

Hypothèses et choix : [`projet/NOTES.md`](projet/NOTES.md), section « Partie défauts rares ».

**Démarche** : l'inclusion devient le défaut rare et passe de 60 à **15 images d'entraînement**, tirées au hasard 5 fois (5 graines). On compare les deux méthodes de la partie 1 :
- Baseline : HOG + LBP + SVM.
- DL : EfficientNet-B0 tronqué, puis régression logistique.

Tous les choix sont faits sur la validation ; le test ne sert qu'une fois.
1. **Perte due à la rareté** : 60 contre 15 inclusions, avec les mêmes réglages que la partie 1.
2. **Baseline réglée à nouveau** sur l'entraînement réduit, pour une référence honnête.
3. **Solutions** :
   - pondération des classes à l'entraînement ;
   - règle de décision favorisant l'inclusion : un seuil sur sa probabilité pour le DL, un bonus dans les votes du SVM pour la baseline.

   Le seuil et le bonus sont choisis en minimisant le coût (inclusion manquée : 95 €, fausse alerte : 20 €, confusion entre deux autres types : 5 €), puis figés dans `config.RARES`.
4. **Test** des systèmes figés, sur les 5 tirages.
5. **Analyse** : sensibilité du seuil aux hypothèses de coût, et erreurs restantes sur l'inclusion.
6. **Autres réseaux** : même protocole avec CLIP et DINOv2, et tableaux « aucune classe rare » contre « une classe rare » pour toutes les méthodes.

**Protocole en 5 tirages** : Avec si peu d'images, le résultat dépend des 15 inclusions gardées : un seul tirage pourrait être favorable ou défavorable par hasard. On refait donc tout le protocole sur **5 tirages**, chacun avec sa graine (0 à 4, `config.RARES["graines"]`). La graine choisit les 15 inclusions parmi les 60, et règle aussi l'augmentation aléatoire des images pour le DL. Les résultats sont donnés pour chaque tirage ou en étendue (min à max) sur les 5. Le seuil et le bonus (solutions) sont choisis une seule fois pour les 5 tirages, puisque c'est cette valeur qui est figée. Les figures qui ne portent que sur un tirage (matrices de confusion, erreurs sur l'inclusion) utilisent la graine 0.

**Sorties** dans `projet/sorties/rares/` :

| Fichier | Contenu |
|---|---|
| `comparaison_complet_vs_reduit.csv` | 60 contre 15 inclusions, graine 0 : rappel, précision, F1, accuracy et coût, avec l'écart. |
| `resultats_par_graine.csv` | Les mêmes métriques pour chaque graine, scénario et méthode. |
| `synthese_multi_graines.csv` | Étendue (min à max) de chaque métrique sur les 5 graines. |
| `matrices_confusion_reduit.png` | Matrices de confusion baseline et DL avec 15 inclusions (validation, graine 0, normalisées par ligne). |
| `matrice_confusion_reduit_effectifs.png` | Les mêmes, en nombres d'images. |
| `baseline_reglee.csv` | Par tirage : baseline avec les réglages de la partie 1, baseline réglée à nouveau, et DL (inclusions détectées, accuracy, coût, réglage retenu). |
| `baseline_reglee_grilles.csv` | Détail de la recherche en grille de chaque tirage (seulement avec `--regler`). |
| `solutions_validation.csv` | Les 8 systèmes comparés (méthode × pondération × règle), par tirage : inclusions détectées, fausses alertes, accuracy, coût. |
| `courbe_cout_seuil.csv`, `courbe_cout_bonus.csv` | Coût total sur les 5 tirages pour chaque seuil (DL) ou bonus (baseline) testé. |
| `courbes_cout.png` | Ces deux courbes, en coût moyen par tirage, avec la valeur retenue et la valeur figée. |
| `choix_phase4.json` | Système au coût moyen le plus bas sur la validation. |
| `test_resultats_par_tirage.csv` | Test, par système et par tirage : inclusions détectées, fausses alertes, accuracy, coût total et pour 100 tôles. |
| `test_rappel_par_type.csv` | Rappel de chaque type de défaut par système (graine 0), avec intervalle de confiance à 95 %. |
| `test_confusion_*.png` | Une matrice de confusion par système testé (test, graine 0). |
| `sensibilite_couts.csv` | Seuil choisi et coût selon le rapport entre le coût d'une inclusion manquée et celui d'une fausse alerte. |
| `test_decomposition_couts.csv` | Coût de chaque système sur le test, réparti entre inclusions manquées, fausses alertes et confusions. |
| `test_erreurs_inclusion.png` | Images du test mal classées autour de l'inclusion, avec leur probabilité d'inclusion. |
| `ecarts_classe_rare_validation.csv`, `ecarts_classe_rare_test.csv` | Pour la baseline, EfficientNet, CLIP et DINOv2 : inclusions détectées et coût pour 100 tôles, sans puis avec classe rare, et avec solution. |

## Partie 3 : maintenance des pompes (SKAB)

Hypothèses et choix : [`projet/NOTES.md`](projet/NOTES.md), section « Partie pompes ».

**Démarche** :
1. **Données** : découpage par expérience (jamais au hasard), fenêtres de 12 s décalées de 4 s, normalisation calculée sur l'entraînement seul. L'entraînement ne contient que du fonctionnement normal.
2. **Modèles**, qui donnent tous deux comme score d'anomalie une erreur de reconstruction :
   - baseline : statistiques de chaque capteur sur la fenêtre, puis PCA, réglée en grille sur la validation ;
   - DL : autoencodeur dense (256, 64, 16, 64, 256) entraîné sur 150 époques.
3. **Seuil d'alerte** choisi par méthode en minimisant le coût sur la validation (panne manquée : 10 000 €, fausse alerte : 200 € par déplacement). Les repères « jamais d'alerte » et « toujours en alerte » servent de comparaison.
4. **Test** une seule fois : coût, pannes manquées, fausses alertes et délai de détection, expérience par expérience.

**Sorties** dans `projet/sorties/pompes/` :

| Fichier | Contenu |
|---|---|
| `validation_grille_baseline.csv` | Configurations de la baseline testées (statistiques, nombre de composantes) avec leur coût. |
| `validation_courbe_seuil_baseline_pca.csv`, `validation_courbe_seuil_autoencodeur.csv` | Pour chaque seuil testé : coût, pannes manquées, fausses alertes, délai médian. |
| `validation_cout_seuil.png` | Coût selon le seuil pour chaque méthode, avec le seuil retenu et les repères sans modèle. |
| `validation_comparatif.csv` | Baseline contre autoencodeur au seuil retenu (validation). |
| `test_comparatif.csv` | Même comparaison sur le test : coût, pannes manquées, fausses alertes, délai médian. |
| `test_par_experience.csv` | Détail par expérience de test : panne manquée, fausses alertes, délai. |
| `test_exemples.png` | Score d'anomalie dans le temps pour une expérience de chaque type, avec le seuil et la zone d'anomalie réelle. |
