# Notes à prendre en compte sur l'implémentation du projet

## Hypothèses & choix

### Partie inspection (NEU : détection & localisation de défauts sur une tôle en métal)

#### Hypothèses

1. **Seuil d'IoU fixe (`0.3`) :** Un opérateur inspecte chaque défaut détecté. On suppose que l'opérateur peut retrouver le défaut aisément si une boîte de détection (prédite par le système) est un peu décalée, et on partira de l'hypothèse qu'une erreur d'une demi-taille de plus est acceptable. Les boîtes annotées (vérité) ne sont déjà pas précises sur le dataset NEU, alors un IoU exigeant n'aurait pas de sens.

2. **Evaluation des coûts pour déterminer le seuil de détection optimal :** Pour régler le seuil de détection (seuil de confiance minimal exigé pour décider qu'un défaut est vraiment détecté et donc lancer une alerte), on se base sur des coûts hypothétiques pour le coût d'une intervention d'un technicien pour vérifier la tôle, et pour le coût de laisser passer une tôle qui a des défauts non détectés. Chaque erreur est comptée au niveau où elle coûte réellement de l'argent. Nous avons tenté de simuler un système un minimum "réaliste" (même si imparfait) où :
    - Chaque **fausse alerte** (boîte prédite qui ne correspond à aucun vrai défaut) est comptabilisée : elle coûte du temps à un opérateur qui vérifie une zone saine / potentiellement écartée (perte inutile).
    - Un **défaut manqué (faux négatif)** est comptabilisé uniquement si AUCUN autre défaut n'a été déjà détecté sur cette même tôle (aucun vrai positif). On part du principe que dès qu'un défaut est détecté sur une tôle, elle est écartée et ne partira pas vers une chaîne d'assemblage/un client où le défaut posera problème, donc ses autres défauts ne coûtent plus rien. Plusieurs défauts manqués n'augmentent pas le coût de valider la tôle défectueuse, il est défini globalement sur l'action de la laisser passer, pas par défaut compté. 
    - Si une tôle n'a que des faux positifs et des défauts manqués, on suppose que le technicien ne vérifie que les zones faussement alertées, et laisse tout de même passer la tôle.


#### Choix
- Coût d'une tôle défectueuse validée/livrée fixé à 100€
- Coût d'une tôle saine écartée ou revérifiée (fausse alerte) : 10€

### Partie défauts rares

#### Hypothèses

1. **Le défaut étudié est l'inclusion :** Il fallait choisir un seul type de défaut à rendre rare, et nous l'avons fait sur la validation, sans regarder le test. Une inclusion, c'est un corps étranger (oxyde, laitier) resté emprisonné dans le métal. Sur une ligne bien réglée avec une coulée propre, on peut raisonnablement supposer que c'est un défaut rare. C'est pourtant l'un des plus graves : il fragilise la tôle et peut la faire fissurer chez le client, et sa cause se trouve en amont, dans la coulée. Enfin, c'était déjà le type le plus fragile de notre système : en validation, c'est le seul sur lequel le modèle de deep learning de la partie 1 se trompait encore. Si la rareté devait faire mal quelque part, c'était là.

2. **On ne réduit que l'entraînement :** On garde 15 inclusions sur 60 dans l'entraînement, et on ne touche ni à la validation ni au test. Si on réduisait aussi ces deux jeux, on n'aurait plus assez d'inclusions pour mesurer ce que le système vaut sur ce défaut. Tout le projet utilise le même découpage (`tp.decoupage_neu()`). Comme ce découpage dépend de l'organisation des fichiers sur le disque, toute l'équipe utilise la même installation de NEU-DET (voir README).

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

12. **Fixer la règle de décision avant de voir le test :** On garde le système le moins cher en moyenne, en vérifiant tirage par tirage ; à une image près, on préfère le plus simple. C'est ce qui nous a fait retenir **EfficientNet + seuil 0,03** : la pondération ne changeait rien, ni pour le réseau ni pour la référence. Pour la comparaison, la référence est mesurée avec sa meilleure solution, le bonus de 0,7.

13. **Comparer avec deux autres réseaux, CLIP et DINOv2 :** On voulait savoir si la résistance à la rareté venait du deep learning en général ou d'EfficientNet en particulier. CLIP a appris sur 400 millions de paires image-texte, DINOv2 sans aucune étiquette. Les deux sont utilisés comme EfficientNet : gelés, suivis de la même régression logistique.

14. **Pas d'augmentation pour ces deux réseaux :** Chaque image n'a qu'une seule représentation, calculée une fois pour toutes. Entre deux tirages, seules les 15 inclusions changent. C'est une différence avec EfficientNet, qui garde l'augmentation de la partie 1, et il faut l'avoir en tête en lisant les résultats.

15. **Les ajouter sans tricher, alors que le test d'EfficientNet était déjà mesuré :** Leurs seuils ont été choisis sur la validation, puis figés dans `config.RARES` (0,05 pour CLIP, 0,16 pour DINOv2) avant de mesurer leur test. Le pipeline refuse d'ailleurs de mesurer leur test tant que le seuil n'est pas figé. Ils servent uniquement de comparaison : ils ne changent pas le système retenu.


#### À retenir 

- Sur le test, une classe rare coûte en moyenne 4 à 7 inclusions sur 100 aux trois réseaux, 16 à la baseline.
- EfficientNet + seuil 0,03 reconnaît 99 à 100 inclusions sur 100 selon le tirage, pour 8 à 11 fausses
  alertes sur 500 tôles (34 € pour 100 tôles, contre 107 € sans seuil). Le seuil reste rentable pour un
  rapport de coûts entre 2 et 20, mais sa meilleure valeur en dépend (0,01 au-delà de 10).
- Le seuil est bien plus bas que la valeur théorique 20 / 115 ≈ 0,17 : les probabilités du modèle sont
  mal calibrées. C'est la principale fragilité sur des images de la ligne.
- Recommandation : déployer sous conditions (pilote, vérification de chaque alerte, suivi des fausses
  alertes, ajout des inclusions confirmées).

### Partie pompes (SKAB : détection d'anomalies sur les capteurs d'une pompe)

#### Hypothèses

1. **Une expérience est un essai complet :** Chaque expérience SKAB dure 12 à 20 minutes : le plus souvent du fonctionnement normal, puis un seul segment d'anomalie. L'évaluation de chaque essai se fait séparément : est-ce que la panne est détectée, combien de fausses alertes avant, au bout de combien de temps.

2. **Seul le fonctionnement normal sert à apprendre :** Les pannes sont rares et de natures très différentes (vanne, fuite, balourd, cavitation...), on ne peut pas supposer en avoir des exemples. Les modèles apprennent donc à quoi ressemble un fonctionnement normal, et signalent ce qui s'en écarte.

3. **Le "normal" dépend de la session d'enregistrement :** Le fichier `anomaly-free` (8 février) ne représente pas les expériences `valve1` et `valve2` (9 mars) : leurs accéléromètres et leur débit sont décalés de 40 à 60 écarts-types, même sans anomalie. Un modèle entraîné sur ce seul fichier jugeait toute la session de mars anormale. On suppose donc qu'en production on dispose, pour une pompe donnée, de quelques minutes de fonctionnement normal : on ajoute à l'entraînement le début normal (avant la première anomalie) de 8 expériences, au moins une par session.

4. **Une alerte ne regarde que le passé :** Une fenêtre prend l'étiquette de son dernier point, et l'alerte est datée de la fin de la fenêtre. Le système ne voit jamais ce qui se passe après l'instant où il décide.

5. **Evaluation des coûts pour déterminer le seuil d'alerte :** Chaque erreur est comptée là où elle coûte réellement de l'argent :
    - Une **fausse alerte** (alerte alors qu'il n'y a pas d'anomalie) coûte un déplacement de technicien : 300 €. Des alertes rapprochées comptent pour un seul déplacement : un nouveau déplacement n'est compté que s'il arrive au moins N s après le précédent. Sans cela, rester en alerte en permanence ne coûterait qu'une fausse alerte par expérience, et le meilleur seuil serait "toujours alerter". Ces N s sont arbitraires : en les allongeant, la fausse alerte coûte de moins en moins, et au-delà de la durée d'un essai on retombe dans ce cas.
    - Une **panne manquée** (aucune alerte pendant l'anomalie) coûte 5 000 € : arrêt non planifié et réparation en urgence. Une seule alerte pendant l'anomalie suffit à compter la panne comme vue : le technicien intervient.
    - Le **délai de détection** n'entre pas dans le coût : une alerte tardive compte comme réussie, tant qu'elle arrive pendant l'anomalie. On le rapporte à côté, expérience par expérience.

    Le rapport entre les deux coûts, environ 17, pousse à alerter plutôt qu'à manquer une panne, sans aller jusqu'à alerter en permanence. C'est un choix : avec un rapport de 50 (10 000 € contre 200 €), le meilleur seuil était très bas et le système déclenchait beaucoup de fausses alertes. Or un système qui alerte presque tout le temps finit ignoré des opérateurs. Ce rapport traduit donc autant la tolérance de l'usine aux fausses alertes que leur coût direct.

6. **Nos conclusions valent pour ce cadre précis :** Une seule pompe sur un banc d'essai, 34 expériences enregistrées en 3 sessions, dont 17 en test : une panne manquée en plus ou en moins change le coût de 5 000 €. Les expériences `other` sont presque toutes des scénarios de panne différents, et on ne peut pas étendre ces résultats à une autre pompe sans quelques minutes de fonctionnement normal (hypothèse 3).

#### Choix

1. **Deux méthodes entraînées sur le normal seul :** Une référence sans deep learning (moyenne et écart-type de chaque capteur sur la fenêtre, éventuellement la pente, puis une PCA) et un autoencodeur dense (256, 64, 16, 64, 256). Dans les deux cas, le score d'une fenêtre est l'erreur de reconstruction : plus elle est grande, plus la fenêtre s'éloigne du normal. Même principe, même score : la comparaison ne porte que sur le modèle.

2. **Découpage par expérience, jamais au hasard :** Deux fenêtres voisines partagent 87,5 % de leurs points. Un découpage au hasard mettrait presque les mêmes données en entraînement et en test. Entraînement : `anomaly-free` et le début normal de 8 expériences ; validation : 9 expériences complètes ; test : les 17 autres, mesurées une seule fois. Chaque session a au moins une expérience d'entraînement, et les scénarios `other` sont répartis entre validation et test. Le découpage est figé dans `config.POMPES` avant de regarder le test.

3. **Fenêtres de 28 s, décalées de 4 s :** Une fenêtre contient 28 points sur 8 capteurs. Assez long pour des statistiques stables, assez court pour que le début d'une anomalie ne soit pas dilué dans du normal (ce qui retarderait l'alerte). Le pas de 4 s fixe la précision du délai, pour un nombre de fenêtres raisonnable, et la taille de fenêtre en est un multiple. Le TD 3 partait de 32 s : on a essayé d'autres tailles sur la validation et gardé 28 s. Avec 9 expériences, les écarts entre tailles sont faibles : c'est un choix raisonnable, pas un optimum démontré.

4. **Normaliser avec l'entraînement seul :** Moyenne et écart-type du normal d'entraînement, appliqués tels quels à la validation et au test. Sans normalisation, la PCA et l'autoencodeur seraient dominés par les capteurs aux grandes valeurs.

5. **Régler la référence sur la validation :** Grille de 2, 4, 6 ou 8 composantes, avec ou sans la pente (8 configurations). Chacune est jugée avec son propre seuil optimal, et on garde la moins chère : 2 composantes, moyenne et écart-type. Ce réglage est figé dans `config.POMPES`, et l'option `--regler` refait la recherche. L'autoencodeur, lui, est peu réglé (200 époques, goulot de 16, architecture simple) : la comparaison n'est donc pas à son avantage.

6. **Juger sur le coût total plutôt que sur un score par fenêtre :** L'AUC ou le F1 par fenêtre traitent un oubli et une fausse alerte comme s'ils coûtaient pareil, et mesurent des fenêtres plutôt que des pannes. On compte des pannes manquées (fois 5 000 €) et des fausses alertes (fois 300 €), avec le détail expérience par expérience : panne manquée ou non, fausses alertes, délai.

7. **Choisir le seuil en minimisant le coût sur la validation :** Un seuil par méthode, car les échelles de score diffèrent. Les candidats sont des quantiles des scores de validation ; en cas d'égalité de coût, on garde le seuil le plus bas, celui qui manque le moins de pannes. Le seuil est figé avant de mesurer le test.

8. **Deux repères sans modèle dans chaque tableau :** "Jamais d'alerte" et "toujours en alerte". Un modèle qui ne fait pas mieux que "toujours en alerte" ne sert à rien.
 
