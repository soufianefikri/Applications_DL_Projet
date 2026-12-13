# Notes à prendre en compte sur l'implémentation du projet

## Hypothèses & choix

### Partie inspection (NEU : détection & localisation de défauts sur une tôle en métal)

1. **Seuil d'IoU fixe (`0.3`) :** Un opérateur inspecte chaque défaut détecté. On suppose que l'opérateur peut retrouver le défaut aisément si une boîte de détection (prédite par le système) est un peu décalée, et on partira de l'hypothèse qu'une erreur d'une demi-taille de plus est acceptable. Les boîtes annotées (vérité) ne sont déjà pas précises sur le dataset NEU, alors un IoU exigeant n'aurait pas de sens.

2. **Evaluation des coûts pour déterminer le seuil de détection optimal :** Pour régler le seuil de détection (seuil de confiance minimal exigé pour décider qu'un défaut est vraiment détecté et donc lancer une alerte), on se base sur des coûts hypothétiques pour le coût d'une intervention d'un technicien pour vérifier la tôle, et pour le coût de laisser passer une tôle qui a des défauts non détectés. Chaque erreur est comptée au niveau où elle coûte réellement de l'argent. Nous avons tenté de simuler un système un minimum "réaliste" (même si imparfait) où :
    - Chaque **fausse alerte** (boîte prédite qui ne correspond à aucun vrai défaut) est comptabilisée : elle coûte du temps à un opérateur qui vérifie une zone saine / potentiellement écartée (perte inutile).
    - Un **défaut manqué (faux négatif)** est comptabilisé uniquement si AUCUN autre défaut n'a été déjà détecté sur cette même tôle (aucun vrai positif). On part du principe que dès qu'un défaut est détecté sur une tôle, elle est écartée et ne partira pas vers une chaîne d'assemblage/un client où le défaut posera problème, donc ses autres défauts ne coûtent plus rien. Plusieurs défauts manqués n'augmentent pas le coût de valider la tôle défectueuse, il est défini globalement sur l'action de la laisser passer, pas par défaut compté. 
    - Si une tôle n'a que des faux positifs et des défauts manqués, on suppose que le technicien ne vérifie que les zones faussement alertées, et laisse tout de même passer la tôle.