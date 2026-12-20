"""
Calculs de métriques de la partie « défauts rares » : coût des erreurs, rappel, précision, F1,
intervalle de confiance. Partagés par le pipeline (choix des solutions) et par les sorties
(tableaux), ce module ne dépend d'aucun des deux.
"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import config


def calculer_cout_total(y_vrai, y_pred, classe_rare=config.RARES["classe_rare"], couts=None):
    """Calcule le coût total des erreurs de classification selon config.COUTS.

    Une bonne prédiction ne coûte rien. Chaque erreur est facturée selon trois cas :
    classe rare manquée, fausse alerte sur la classe rare, ou confusion entre deux
    types courants. couts : autres hypothèses de coût (analyse de sensibilité), sinon config.COUTS.
    """
    couts = config.COUTS if couts is None else couts
    total = 0.0

    for vrai, predit in zip(y_vrai, y_pred):
        vrai_i, predit_i = int(vrai), int(predit)
        if vrai_i == predit_i:
            continue

        if vrai_i == classe_rare:
            total += couts["rare_mal_identifie"]
        elif predit_i == classe_rare:
            total += couts["fausse_alerte_rare"]
        else:
            total += couts["confusion_courante"]

    return total


def calculer_metriques(y_vrai, y_pred, classe_rare=config.RARES["classe_rare"]):
    """Calcule le rappel, la précision, le F1 sur la classe rare, l'accuracy et le coût."""
    y_vrai_arr = np.asarray(y_vrai)
    y_pred_arr = np.asarray(y_pred)

    precision, rappel, f1, _ = precision_recall_fscore_support(
        y_vrai_arr,
        y_pred_arr,
        labels=[classe_rare],
        zero_division=0,
    )

    nb_vrais_rares = int(np.sum(y_vrai_arr == classe_rare))
    nb_predits_rares = int(np.sum(y_pred_arr == classe_rare))
    vp = int(np.sum((y_vrai_arr == classe_rare) & (y_pred_arr == classe_rare)))

    return {
        "rappel": float(rappel[0]),
        "rappel_str": f"{vp} sur {nb_vrais_rares}",
        "precision": float(precision[0]),
        "precision_str": f"{vp} sur {nb_predits_rares}",
        "vp": vp,
        "nb_vrais_rares": nb_vrais_rares,
        "nb_predits_rares": nb_predits_rares,
        "f1": float(f1[0]),
        "accuracy": float(accuracy_score(y_vrai_arr, y_pred_arr)),
        "cout": float(calculer_cout_total(y_vrai_arr, y_pred_arr, classe_rare=classe_rare)),
    }


def intervalle_wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion k / n (méthode de Wilson).

    Plus fiable que « p ± 1,96 × écart-type » près de 0 ou de 100 %, où celui-ci
    sort de [0, 1] ou devient trop étroit.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denominateur = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denominateur
    demi_largeur = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominateur
    return max(0.0, centre - demi_largeur), min(1.0, centre + demi_largeur)


def decomposer_erreurs(y_vrai, y_pred, classe_rare=config.RARES["classe_rare"]):
    """Nombre d'erreurs de chaque sorte, dans les trois cas du modèle de coût."""
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    rare_vrai, rare_predit = y_vrai == classe_rare, y_pred == classe_rare
    return {
        "inclusions_manquees": int(np.sum(rare_vrai & ~rare_predit)),
        "fausses_alertes": int(np.sum(~rare_vrai & rare_predit)),
        "confusions_courantes": int(np.sum(~rare_vrai & ~rare_predit & (y_vrai != y_pred))),
    }
