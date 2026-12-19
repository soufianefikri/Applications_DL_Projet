"""
Détection d'anomalies sur les pompes (SKAB) :
baseline sans deep learning (PCA sur des statistiques de fenêtre), autoencodeur,
évaluation expérience par expérience et choix du seuil par les coûts.
"""
import itertools as it

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import tp_utils as tp

PARAMS = config.POMPES
COUTS = config.COUTS

# Grille de réglage de la baseline : valeurs à tester sur la validation
GRILLE_BASELINE = {
    "composantes": [2, 4, 6, 8],  # dimensions gardées par la PCA
    "stats": ["ms", "msp"],       # ms = moyenne + écart-type par capteur ; msp = idem + pente
}


##########################################################
# Baseline classique : statistiques de fenêtre + PCA
##########################################################

def descripteurs(X, stats: str):
    """
    Résume chaque fenêtre (n, taille, capteurs) par quelques statistiques par capteur.
    "ms" : moyenne et écart-type ; "msp" : en plus la pente (dernier point - premier point).
    """
    morceaux = [X.mean(axis=1), X.std(axis=1)]
    
    if stats == "msp":
        morceaux.append(X[:, -1] - X[:, 0])
    
    return np.concatenate(morceaux, axis=1)


def ajuster_baseline(X_train, stats: str, composantes: int):
    """StandardScaler + PCA ajustés sur les fenêtres normales : ils apprennent à quoi ressemble un fonctionnement normal."""
    return make_pipeline(StandardScaler(), PCA(n_components=composantes, random_state=config.GRAINE)).fit(
        descripteurs(X_train, stats))


def scores_baseline(baseline: dict, X):
    """Score d'anomalie d'une fenêtre = erreur de reconstruction de la PCA (grande = fonctionnement inhabituel)."""
    scaler, pca = baseline["modele"][0], baseline["modele"][1]
    Z = scaler.transform(descripteurs(X, baseline["reglage"]["stats"]))
    
    return ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(axis=1)


def regler_ou_charger_baseline(donnees: dict, regler: bool = False,
                               cout_manque: float = COUTS["panne_pompe_manquee"],
                               cout_fausse_alerte: float = COUTS["fausse_alerte_pompe"]) -> dict:
    """
    Recharge la baseline fixée dans config, ou (regler=True) teste la grille sur la validation
    et garde la configuration au coût le plus bas (chacune avec son propre seuil optimal).

    Renvoie {"reglage", "modele", "cout_val", "grille"}.
    """
    if regler:
        grille = GRILLE_BASELINE
    else:
        # configuration fixée (listes à un élément, pour ne pas dupliquer la boucle)
        grille = {"composantes": [PARAMS["baseline_composantes"]], "stats": [PARAMS["baseline_stats"]]}

    lignes = []
    meilleur = None
    for stats, composantes in it.product(grille["stats"], grille["composantes"]):
        baseline = {"reglage": {"stats": stats, "composantes": composantes},
                    "modele": ajuster_baseline(donnees["X_train"], stats, composantes)}
        scores_val = [scores_baseline(baseline, exp["X"]) for exp in donnees["val"]]
        choix = choisir_seuil(scores_val, donnees["val"], cout_manque, cout_fausse_alerte, afficher=False)

        lignes.append({**baseline["reglage"], "cout_val": choix["cout"],
                       "pannes_manquees": choix["pannes_manquees"], "fausses_alertes": choix["fausses_alertes"]})
        print(f"  stats {stats}, {composantes} composantes : coût validation {choix['cout']:.0f}€ "
              f"({choix['pannes_manquees']} manquées, {choix['fausses_alertes']} fausses alertes)")

        # strictement meilleur : en cas d'égalité, on garde le réglage vu en premier
        if meilleur is None or choix["cout"] < meilleur["cout_val"]:
            meilleur = {**baseline, "cout_val": choix["cout"]}

    print(f"Référence retenue : {meilleur['reglage']} -> coût validation = {meilleur['cout_val']:.0f}€")
    return {**meilleur, "grille": lignes}


##########################################################
# Autoencodeur (deep learning)
##########################################################

class Autoencodeur(nn.Module):
    """Petit autoencodeur dense : une fenêtre aplatie est comprimée puis reconstruite."""

    def __init__(self, dim_entree: int, latent: int):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Linear(dim_entree, 64), nn.ReLU(),
            nn.Linear(64, latent), nn.ReLU(),
            nn.Linear(latent, 64), nn.ReLU(),
            nn.Linear(64, dim_entree),
        )

    def forward(self, x):
        return self.reseau(x.flatten(1)).view_as(x)


def path_poids_ae():
    return config.MODELES / "pompes_autoencodeur.pt"


def entrainer_ou_charger_ae(X_train, reentrainer: bool = False):
    """Recharge l'autoencodeur sauvegardé dans modeles/, ou l'entraîne sur les fenêtres normales."""
    tp.fixer_graine(config.GRAINE)
    modele = Autoencodeur(X_train.shape[1] * X_train.shape[2], PARAMS["ae_latent"])
    path = path_poids_ae()

    if path.exists() and not reentrainer:
        modele.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"Poids rechargés dans : {path}")
        return modele.eval()

    print(f"Entraînement de l'autoencodeur ({PARAMS['epoques_ae']} époques) sur {len(X_train)} fenêtres normales")
    modele, pertes = tp.entrainer_autoencodeur(modele, X_train, epoques=PARAMS["epoques_ae"])
    print(f"Perte de reconstruction : {pertes[0]:.4f} (époque 1) -> {pertes[-1]:.4f} (dernière époque)")

    torch.save({k: v.cpu() for k, v in modele.state_dict().items()}, path)
    print(f"Poids sauvegardés dans : {path}")
    
    return modele


def scores_ae(modele, X):
    """Score d'anomalie d'une fenêtre = erreur quadratique moyenne de reconstruction de l'autoencodeur."""
    dev = tp.appareil()
    modele = modele.to(dev).eval()
    
    with torch.no_grad():
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        
        return ((modele(Xt) - Xt) ** 2).mean(dim=(1, 2)).cpu().numpy()


##########################################################
# Évaluation expérience par expérience
##########################################################

def compter_interventions(temps_alertes) -> int:
    """
    Nombre de déplacements du technicien déclenchés par des fausses alertes.
    Des alertes rapprochées comptent pour un seul déplacement : une nouvelle alerte ne coûte à nouveau
    que si elle arrive au moins `refractaire_alerte` secondes après le dernier déplacement.
    """
    n, dernier = 0, None
    
    for t in temps_alertes:
        if dernier is None or t - dernier >= PARAMS["refractaire_alerte"]:
            n += 1
            dernier = t
    
    return n


def evaluer_experience(scores, exp: dict, seuil: float) -> dict:
    """
    Résultat d'une expérience pour un seuil donné :
    - "manquee" : aucune alerte pendant l'anomalie (panne non vue) ;
    - "fausses_alertes" : déplacements causés par des alertes hors anomalie ;
    - "delai_s" : secondes entre le début de l'anomalie et la première alerte (None si manquée).
    """
    y, fin = exp["y"], exp["fin"]
    alertes = scores > seuil

    fausses = compter_interventions(fin[alertes & (y == 0)])
    vraies = np.flatnonzero(alertes & (y == 1))
    delai = int(fin[vraies[0]] - fin[np.argmax(y == 1)]) if len(vraies) else None
    
    return {"nom": exp["nom"], "manquee": len(vraies) == 0, "fausses_alertes": fausses, "delai_s": delai}


def resumer(resultats: list[dict], cout_manque: float, cout_fausse_alerte: float) -> dict:
    """Résume les résultats de plusieurs expériences et calcule le coût total avec les hypothèses de coût."""
    manquees = sum(r["manquee"] for r in resultats)
    fausses = sum(r["fausses_alertes"] for r in resultats)
    delais = [r["delai_s"] for r in resultats if r["delai_s"] is not None]
    
    return {"cout": manquees * cout_manque + fausses * cout_fausse_alerte,
            "pannes_manquees": int(manquees),
            "fausses_alertes": int(fausses),
            "delai_median_s": float(np.median(delais)) if delais else None}


def evaluer(scores_par_exp: list, experiences: list[dict], seuil: float,
            cout_manque: float = COUTS["panne_pompe_manquee"],
            cout_fausse_alerte: float = COUTS["fausse_alerte_pompe"]) -> dict:
    """Évalue toutes les expériences avec un seuil. Renvoie {"seuil", "resultats" (par expérience), **résumé}."""
    resultats = [evaluer_experience(s, exp, seuil) for s, exp in zip(scores_par_exp, experiences)]
    
    return {"seuil": seuil, "resultats": resultats, **resumer(resultats, cout_manque, cout_fausse_alerte)}


def references_triviales(experiences: list[dict],
                         cout_manque: float = COUTS["panne_pompe_manquee"],
                         cout_fausse_alerte: float = COUTS["fausse_alerte_pompe"]) -> dict:
    """Deux « systèmes » sans modèle pour situer les coûts : ne jamais alerter, être toujours en alerte."""
    zeros = [np.zeros(len(exp["y"])) for exp in experiences]
    
    return {"Jamais d'alerte": evaluer(zeros, experiences, np.inf, cout_manque, cout_fausse_alerte),
            "Toujours en alerte": evaluer(zeros, experiences, -np.inf, cout_manque, cout_fausse_alerte)}


def choisir_seuil(scores_val: list, experiences_val: list[dict],
                  cout_manque: float = COUTS["panne_pompe_manquee"],
                  cout_fausse_alerte: float = COUTS["fausse_alerte_pompe"],
                  seuils=None, afficher: bool = True) -> dict:
    """
    Choisit, sur la validation, le seuil d'alerte qui minimise le coût total
    (pannes manquées x cout_manque + fausses alertes x cout_fausse_alerte).

    Les seuils candidats sont des quantiles des scores de validation (les échelles de score diffèrent
    d'une méthode à l'autre). En cas d'égalité de coût, on garde le seuil le plus bas
    (celui qui manque le moins de pannes, l'erreur la plus chère).

    Renvoie le résultat du seuil retenu (voir `evaluer`) + "courbe" : une ligne par seuil candidat.
    """
    if seuils is None:
        seuils = np.unique(np.quantile(np.concatenate(scores_val), np.linspace(0.0, 0.999, 200)))

    courbe = []
    meilleur = None
    
    for seuil in sorted(seuils):  # ordre croissant : en cas d'égalité, le seuil le plus bas reste retenu
        evaluation = evaluer(scores_val, experiences_val, float(seuil), cout_manque, cout_fausse_alerte)
        courbe.append({k: v for k, v in evaluation.items() if k != "resultats"})
        if meilleur is None or evaluation["cout"] < meilleur["cout"]:
            meilleur = evaluation

    if afficher:
        print(f"Seuil retenu sur la validation : {meilleur['seuil']:.4g}\n"
              f"(coûts : panne manquée {cout_manque}€, fausse alerte {cout_fausse_alerte}€)\n"
              f"> Coût total : {meilleur['cout']:.0f}€\n"
              f"> {meilleur['pannes_manquees']} pannes manquées sur {len(experiences_val)} expériences, "
              f"{meilleur['fausses_alertes']} fausses alertes, délai médian {meilleur['delai_median_s']} s")
    
    return {**meilleur, "courbe": courbe}

