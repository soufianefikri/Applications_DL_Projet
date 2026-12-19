# TO DO

- Partie 1 : inspection (100%)
- Partie 2 : défauts rares
- Partie 3 : pompes

## Points d'attention

1. **Défauts rares :** faire attention à bien utiliser le découpage NEU unifié (`config.py`) avec validation (même découpage que partie 1)

2. **Défauts rares :** comparer entraînement quand il n'y a aucune classe rare (toutes les classes à effectif 60) vs. il y a 1 classe rare (effectif 15 pour celle-ci uniquement) -> **évaluer les pertes/gains (impact) d'avoir un défaut rare dans le dataset**. Peut faire par ex. un tableau baseline / CLIP / Dino, colonnes : *pas de classe rare* vs *1 classe rare* et *écart entre les deux*

3. **Pompes :** mettre une validation dans le split du dataset (pas présente dans le bout de code du début de brique à la fin du td3)

4. **Pompes :** voir quelles anomalies sont manquées / fausses alertes sur quelles fenêtres

## En cours

### ~~Partie 1 inspection~~

* ~~Classification : baseline réglable / chargement du modèle DL avec régression logistique sur couche k+1 / test~~

* ~~Classification : sorties (matrice de confusion, exemples de bons classements/mauvais, precision/recall par classe, tableau de comparaison des accuracy baseline vs modèle), métriques sur un csv~~

* ~~Localisation (YOLO) : charger NEU pour YOLO, baseline réglable, fine-tuning de YOLO, seuil de confiance, résultats + différents réglagles de baseline~~

* ~~Localisation : sorties (courbes, exemples de bonnes/mauvaises détections/oublis), métriques sur un csv~~

* ~~Monter le pipeline complet : classif + loc tout in 1 go.~~


### Partie 3 : Pompes 