# Projet Usine 4.0

Le sujet, l'architecture du dépôt du groupe et la notation sont dans [`SUJET.md`](SUJET.md).

Ce dossier reçoit le projet du groupe : le code du pipeline et le rapport (`rapport.pdf`).

---

Les hypothèses considérées et autres détails/choix à prendre en compte sur l'implémentation du projet sont expliqués dans [`NOTES.md`](NOTES.md).

Pré-requis : télécharger le dataset NEU-DET (par exemple depuis : https://www.kaggle.com/datasets/zy12345/neudet) -> contenu de l'archive à placer dans le dossier `NEU` dans `donnees`.


### Partie « défauts rares »

    uv run python projet/run.py --parties rares               # environ 20 s avec projet/cache/
    uv run python projet/run.py --parties rares --reentrainer # tout recalculer : environ 18 min (CPU)
    uv run python projet/run.py --parties rares --regler      # refaire en plus la recherche en grille
                                                              # de la baseline : environ 10 min de plus

Sans `projet/cache/`, la commande normale recalcule tout (environ 18 min). Le pipeline vérifie
lui-même que les résultats recalculés retrouvent ceux des étapes précédentes.

Résultats dans `projet/sorties/rares/` :
- `synthese_multi_graines.csv` : perte due à la rareté (validation, 5 tirages) ;
- `baseline_reglee.csv` : baseline réglée sur l'entraînement réduit ;
- `solutions_validation.csv`, `courbe_cout_seuil.csv` : solutions comparées, choix du seuil ;
- `test_resultats_par_tirage.csv`, `test_rappel_par_type.csv` : résultats sur le test ;
- `sensibilite_couts.csv`, `test_erreurs_inclusion.png` : analyse des erreurs et des hypothèses de coût.

Configuration figée avant la mesure sur le test : `config.RARES` (`solution_dl`, `solution_baseline`).
