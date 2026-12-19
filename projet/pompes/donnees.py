"""
Données SKAB pour la partie pompes : liste des expériences, découpage, normalisation, fenêtres.

Découpage (fixé dans config.POMPES, pas de hasard !) :
- entraînement : le fichier anomaly-free et le début normal (avant la première anomalie) de quelques expériences ;
- validation : quelques expériences complètes (choix du réglage de la baseline et du seuil) ;
- test : toutes les autres expériences, mesurées une seule fois à la fin.
"""
import numpy as np
import pandas as pd

import config
import tp_utils as tp

PARAMS = config.POMPES
CAPTEURS = tp.SKAB_CAPTEURS


##########################################################
# Expériences et découpage
##########################################################

def lister_experiences(skab: dict) -> dict:
    """
    Renvoie {nom: DataFrame} pour les 34 expériences avec anomalies.
    Les noms sont ceux des fichiers SKAB : "valve1/0", "valve2/3", "other/12"...
    """
    experiences = {}
    
    for i, df in enumerate(skab["valve1"]):
        experiences[f"valve1/{i}"] = df
    for i, df in enumerate(skab["valve2"]):
        experiences[f"valve2/{i}"] = df
    for i, df in enumerate(skab["other"], start=1):  # les fichiers "other" sont numérotés (1-14)
        experiences[f"other/{i}"] = df
    
    return experiences


def decouper(noms: list[str]):
    """Renvoie (noms_entrainement, noms_validation, noms_test) : les deux premiers sont listés dans config, le test est tout le reste."""
    def noms_config(cle):
        return [f"{groupe}/{i}" for groupe, indices in PARAMS[cle].items() for i in indices]

    train, val = noms_config("train"), noms_config("val")
    inconnues = [nom for nom in train + val if nom not in noms]
    
    if inconnues:
        raise ValueError(f"Expériences introuvables : {inconnues}")
    if set(train) & set(val):
        raise ValueError(f"Expériences à la fois en entraînement et en validation : {sorted(set(train) & set(val))}")
    
    test = [nom for nom in noms if nom not in train and nom not in val]
    
    return train, val, test


def debut_normal(df):
    """Les points d'une expérience avant sa première anomalie (la seule partie connue comme normale)."""
    return df.iloc[: int(df["anomaly"].to_numpy().argmax())]


##########################################################
# Normalisation et fenêtres
##########################################################

def fenetrer(df, moyenne, ecart_type, nom: str = "") -> dict:
    """
    Normalise une expérience avec les statistiques de l'ENTRAÎNEMENT, puis la découpe en fenêtres.

    Une fenêtre prend l'étiquette de son DERNIER point (anomalie ou non) : une alerte à l'instant t ne
    regarde que le passé, comme en situation réelle. `fin` est l'instant (en secondes depuis le début
    de l'expérience) où se termine chaque fenêtre.

    Renvoie {"nom", "X" (n_fenetres, taille, 8 capteurs), "y" (0/1), "fin"}.
    """
    serie = ((df[CAPTEURS].to_numpy() - moyenne) / ecart_type).astype(np.float32) # conversion en float32, ne jamais oublier...
    anomalie = df["anomaly"].to_numpy().astype(int) if "anomaly" in df else np.zeros(len(df), dtype=int)

    X = tp.fenetres_glissantes(serie, PARAMS["taille_fenetre"], PARAMS["pas"])
    fin = np.arange(len(X)) * PARAMS["pas"] + PARAMS["taille_fenetre"] - 1
    
    return {"nom": nom, "X": X, "y": anomalie[fin], "fin": fin}


def preparer_donnees() -> dict:
    """
    Charge SKAB et renvoie le découpage prêt à l'emploi :
    - "X_train" : fenêtres de fonctionnement normal (anomaly-free + début normal des expériences d'entraînement),
      seul jeu qui sert à ajuster les modèles ;
    - "val" : liste d'expériences complètes fenêtrées (voir `fenetrer`), pour régler et choisir le seuil ;
    - "test" : idem, pour l'évaluation finale.
    """
    skab = tp.charger_skab()
    experiences = lister_experiences(skab)
    noms_train, noms_val, noms_test = decouper(list(experiences))

    # parties normales d'entrainement : fenêtrées séparément : aucune fenetre sur deux parties
    normaux = [skab["anomaly-free"]] + [debut_normal(experiences[nom]) for nom in noms_train]

    # statistiques calculées sur l'entrainement seul, appliquées telles quelles à tout le reste
    tout_normal = pd.concat(normaux)[CAPTEURS]
    moyenne = tout_normal.mean().to_numpy()
    ecart_type = tout_normal.std().to_numpy() + 1e-8 # petit biais pour éviter la division par zéro

    X_train = np.concatenate([fenetrer(df, moyenne, ecart_type)["X"] for df in normaux])
    val = [fenetrer(experiences[nom], moyenne, ecart_type, nom) for nom in noms_val]
    test = [fenetrer(experiences[nom], moyenne, ecart_type, nom) for nom in noms_test]

    print(f"Données prêtes : {len(X_train)} fenêtres d'entraînement (normal : anomaly-free + début de "
          f"{len(noms_train)} expériences), {len(val)} expériences de validation, {len(test)} expériences de test.")
    print(f"Fenêtres de {PARAMS['taille_fenetre']} s, pas de {PARAMS['pas']} s.")
    
    return {"X_train": X_train, "val": val, "test": test}
