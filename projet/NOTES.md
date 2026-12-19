# Notes à prendre en compte sur l'implémentation du projet

## Hypothèses & choix

### Partie inspection (NEU : détection & localisation de défauts sur une tôle en métal)

1. **Seuil d'IoU fixe (`0.3`) :** Un opérateur inspecte chaque défaut détecté. On suppose que l'opérateur peut retrouver le défaut aisément si une boîte de détection (prédite par le système) est un peu décalée, et on partira de l'hypothèse qu'une erreur d'une demi-taille de plus est acceptable. Les boîtes annotées (vérité) ne sont déjà pas précises sur le dataset NEU, alors un IoU exigeant n'aurait pas de sens.

2. **Evaluation des coûts pour déterminer le seuil de détection optimal :** Pour régler le seuil de détection (seuil de confiance minimal exigé pour décider qu'un défaut est vraiment détecté et donc lancer une alerte), on se base sur des coûts hypothétiques pour le coût d'une intervention d'un technicien pour vérifier la tôle, et pour le coût de laisser passer une tôle qui a des défauts non détectés. Chaque erreur est comptée au niveau où elle coûte réellement de l'argent. Nous avons tenté de simuler un système un minimum "réaliste" (même si imparfait) où :
    - Chaque **fausse alerte** (boîte prédite qui ne correspond à aucun vrai défaut) est comptabilisée : elle coûte du temps à un opérateur qui vérifie une zone saine / potentiellement écartée (perte inutile).
    - Un **défaut manqué (faux négatif)** est comptabilisé uniquement si AUCUN autre défaut n'a été déjà détecté sur cette même tôle (aucun vrai positif). On part du principe que dès qu'un défaut est détecté sur une tôle, elle est écartée et ne partira pas vers une chaîne d'assemblage/un client où le défaut posera problème, donc ses autres défauts ne coûtent plus rien. Plusieurs défauts manqués n'augmentent pas le coût de valider la tôle défectueuse, il est défini globalement sur l'action de la laisser passer, pas par défaut compté. 
    - Si une tôle n'a que des faux positifs et des défauts manqués, on suppose que le technicien ne vérifie que les zones faussement alertées, et laisse tout de même passer la tôle.

### Partie défauts rares

#### Hypothèses

1. **Le défaut étudié est l'inclusion :** Il fallait choisir un seul type de défaut à rendre rare, et nous l'avons fait sur la validation, sans regarder le test. Une inclusion, c'est un corps étranger (oxyde, laitier) resté emprisonné dans le métal. Sur une ligne bien réglée avec une coulée propre, on peut raisonnablement supposer que c'est un défaut rare. C'est pourtant l'un des plus graves : il fragilise la tôle et peut la faire fissurer chez le client, et sa cause se trouve en amont, dans la coulée. Enfin, c'était déjà le type le plus fragile de notre système : en validation, c'est le seul sur lequel le modèle de deep learning de la partie 1 se trompait encore. Si la rareté devait faire mal quelque part, c'était là.

2. **On ne réduit que l'entraînement :** On garde 15 inclusions sur 60 dans l'entraînement, et on ne touche ni à la validation ni au test. Si on réduisait aussi ces deux jeux, on n'aurait plus assez d'inclusions pour mesurer ce que le système vaut sur ce défaut. Tout le projet utilise le même découpage (`tp.decoupage_neu()`).

3. **Le résultat dépend des 15 images tirées :** En production, les 15 premières inclusions rencontrées ne seront pas forcément représentatives. Plutôt que de cacher cette variabilité derrière un seul tirage, on répète l'expérience sur 5 tirages (graines 0 à 4, la graine 0 servant de référence pour les tableaux). Pour le modèle de deep learning, la graine change aussi l'augmentation des images : on ne peut donc pas séparer l'effet du tirage de celui de l'augmentation.

4. **Se tromper de type coûte quelque chose, même quand la tôle est écartée :** Dans la partie 1, une tôle est écartée dès qu'un défaut y est détecté, quel que soit son type. Une erreur de type n'envoie donc aucune tôle défectueuse chez le client. Mais chaque type de défaut renvoie à une cause différente sur la ligne : si on se trompe de type, l'équipe cherche la panne au mauvais endroit, et le défaut continue d'apparaître le temps de comprendre l'erreur.

5. **Evaluation des coûts pour régler le seuil de décision :** Pour que nos coûts restent cohérents avec ceux de la partie 1, on les exprime tous en temps de travail, sur la base du coût horaire du travail dans l'industrie en France en 2025, 47,7 € (Insee). On a cherché à simuler une situation un minimum réaliste, où :
    - Une **inclusion mal identifiée** coûte 95 € : la tôle est bien écartée, mais un agent de maintenance et un agent qualité passent environ une heure sur une fausse piste avant de revenir à la bonne cause.
    - Une **fausse alerte sur l'inclusion** (un autre défaut pris pour une inclusion) coûte 20 € : un technicien qualité vérifie la traçabilité de la coulée pour rien, environ 25 minutes.
    - Une **confusion entre deux défauts courants** coûte 5 € : l'opérateur la repère vite, en quelques minutes.

    Ce qui compte vraiment pour le seuil, c'est le rapport entre oublier une inclusion et déclencher une fausse alerte, environ 5. Autrement dit, mieux vaut signaler une inclusion de trop que d'en laisser passer une. Comme ces montants restent des hypothèses, on a vérifié que la recommandation tenait pour un rapport allant de 2 à 20.

6. **Le défaut a déjà été repéré sur la tôle :** Notre système ne cherche pas où est le défaut, il dit de quel type il s'agit. On suppose que la localisation est faite en amont par le système d'inspection de la partie 1.

7. **Nos conclusions valent pour ce cadre précis :** Un seul type de défaut, et des images publiques qui viennent toutes de la même source. On ne peut pas les étendre telles quelles aux autres défauts ni aux images d'une autre ligne.

#### Choix

1. **Reprendre les deux méthodes de la partie 1 :** D'un côté une référence sans deep learning (descripteurs HOG et LBP, puis un SVM), de l'autre EfficientNet-B0 pré-entraîné, gelé et coupé après `features[:7]`, suivi d'une régression logistique. En gardant exactement les mêmes méthodes, ce qu'on mesure, c'est l'effet de la rareté et rien d'autre. Et comme seul le classifieur final apprend sur nos images, l'approche convient bien quand on n'a presque pas de données.

2. **Garder les réglages de la partie 1 pour mesurer la perte :** Si on changeait les réglages en même temps que les données, on ne saurait plus ce qui fait varier le résultat.

3. **Tout choisir sur la validation, et ne regarder le test qu'une fois :** Les réglages, le seuil et le système retenu sont tous choisis sur la validation, puis figés dans `config.RARES` avant de mesurer le test. Pour éviter les erreurs, le pipeline vérifie lui-même chaque tirage (bons effectifs, aucune image partagée entre entraînement, validation et test, tirage reproductible), s'assure qu'il retrouve à l'identique les résultats des étapes précédentes, et nous avertit si quelqu'un modifie la configuration après la mesure du test.

4. **Juger sur le coût total plutôt que sur l'accuracy ou le F1 :** Ces deux mesures traitent un oubli et une fausse alerte comme s'ils coûtaient pareil, ce qui est faux ici (hypothèse 5).

5. **Donner l'incertitude honnêtement :** Avec 5 tirages seulement, un écart-type ne voudrait pas dire grand-chose : on donne plutôt le minimum et le maximum. Sur le test, on donne pour chaque type un intervalle de confiance à 95 % (méthode de Wilson, fiable même près de 100 %). Et on lit les écarts en nombre d'images : une image vaut environ 3 points de rappel en validation (30 images par type), et 1 point sur le test (100 images).

6. **Ramener le coût à 100 tôles :** Le test (600 images) et la validation (180) n'ont pas la même taille, donc leurs coûts totaux ne se comparent pas directement. Un coût « pour 100 tôles » parle aussi davantage à la direction.

7. **Donner sa chance à la référence sur 15 images :** Ses réglages avaient été choisis pour 60 inclusions. Pour que la comparaison soit juste, on refait sa recherche de réglages sur chaque tirage réduit, avec la même grille et le même critère qu'en partie 1 (54 configurations). Un seul réglage change : gamma passe de « scale » à 0,001, ce qui rend la frontière du SVM plus lisse. Les réglages trouvés sont figés dans `config.RARES["reglages_baseline_reduite"]`, et l'option `--regler` permet de refaire la recherche.

8. **Pondérer les classes contre le déséquilibre :** Avec 15 inclusions contre 60 images pour chaque autre type, le classifieur apprend que l'inclusion est rare et la défavorise. En donnant environ 4 fois plus de poids à chaque inclusion pendant l'apprentissage, on compense ce déséquilibre sans toucher aux données.

9. **Ajouter un seuil propre à l'inclusion :** Par défaut, le modèle choisit le type le plus probable, comme si toutes les erreurs coûtaient pareil. Or toutes ses erreurs sont des inclusions oubliées, cinq fois plus chères qu'une fausse alerte. On décide donc qu'une image est une inclusion dès que sa probabilité dépasse un seuil, même si un autre type est plus probable. Le SVM, lui, ne donne pas de probabilités : on lui ajoute un bonus en faveur de l'inclusion, qui déplace la frontière entre l'inclusion et chacun des autres types. Avec un bonus nul, on retrouve exactement ses prédictions d'origine.

10. **Tester chaque solution sur les deux méthodes :** Seules puis combinées. Sinon, si le deep learning gagnait, on ne saurait pas si c'est grâce au réseau ou grâce à la solution.

11. **Choisir le seuil en minimisant le coût :** Le seuil est celui qui coûte le moins sur la validation, avec une seule valeur pour les 5 tirages, puisque c'est elle qu'on figera. Quand plusieurs seuils donnent le même coût, on prend celui du milieu, moins sensible au hasard. Et si le meilleur seuil tombe au bord de la grille, on élargit la grille avant de conclure.

12. **Fixer la règle de décision avant de voir le test :** On garde le système le moins cher en moyenne, en vérifiant tirage par tirage ; à une image près, on préfère le plus simple. C'est ce qui nous a fait retenir **EfficientNet + seuil 0,04** : la pondération n'apportait plus rien une fois le seuil réglé. Pour la comparaison, la référence est mesurée avec sa meilleure solution, le bonus de 0,5.

13. **Comparer avec deux autres réseaux, CLIP et DINOv2 :** On voulait savoir si la résistance à la rareté venait du deep learning en général ou d'EfficientNet en particulier. CLIP a appris sur 400 millions de paires image-texte, DINOv2 sans aucune étiquette. Les deux sont utilisés comme EfficientNet : gelés, suivis de la même régression logistique.

14. **Pas d'augmentation pour ces deux réseaux :** Chaque image n'a qu'une seule représentation, calculée une fois pour toutes. Entre deux tirages, seules les 15 inclusions changent. C'est une différence avec EfficientNet, qui garde l'augmentation de la partie 1, et il faut l'avoir en tête en lisant les résultats.

15. **Les ajouter sans tricher, alors que le test d'EfficientNet était déjà mesuré :** Leurs seuils ont été choisis sur la validation, puis figés dans `config.RARES` (0,08 pour CLIP, 0,01 pour DINOv2) avant de mesurer leur test. Le pipeline refuse d'ailleurs de mesurer leur test tant que le seuil n'est pas figé. Ils servent uniquement de comparaison : ils ne changent pas le système retenu.




#### À retenir 

- Sur le test, une classe rare coûte 4 à 6 inclusions sur 100 aux trois réseaux, 20 à la baseline.
- EfficientNet + seuil 0,04 reconnaît 100 inclusions sur 100 sur les 5 tirages, pour 2 à 5 fausses
  alertes sur 500 tôles, quel que soit le rapport de coûts entre 2 et 20.
- Le seuil est bien plus bas que la valeur théorique 20 / 115 ≈ 0,17 : les probabilités du modèle sont
  mal calibrées. C'est la principale fragilité sur des images de la ligne.
- Recommandation : déployer sous conditions (pilote, vérification de chaque alerte, suivi des fausses
  alertes, ajout des inclusions confirmées).

#### Reproduire

    uv run python projet/run.py --parties rares               # environ 20 s avec projet/cache/
    uv run python projet/run.py --parties rares --reentrainer # tout recalculer : environ 20 min (CPU)
    uv run python projet/run.py --parties rares --regler      # + recherche en grille : environ 10 min

Configuration : `config.RARES`. Sorties : `projet/sorties/rares/` (phase 2 : `synthese_multi_graines.csv` ;
phase 3 : `baseline_reglee.csv` ; phase 4 : `solutions_validation.csv`, `courbe_cout_seuil.csv` ;
test : `test_resultats_par_tirage.csv`, `test_rappel_par_type.csv` ; analyse : `sensibilite_couts.csv`,
`test_erreurs_inclusion.png` ; écarts par réseau : `ecarts_classe_rare_validation.csv`,
`ecarts_classe_rare_test.csv`).
