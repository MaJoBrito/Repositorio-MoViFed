"""Fusiona probabilidades en el orden video, audio y fisiología.

La máscara renormaliza los pesos entre entradas disponibles. Si faltan todas, la probabilidad es
NaN.
"""

import numpy as np

MODALIDADES = ("video", "audio", "fisio")
_EPS = 1e-6


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fusionar(probs, mascaras, metodo="logit", pesos=None):
    """probs, mascaras: arrays (N, 3). Devuelve p_fusionada (N,), NaN si no hay nodos."""
    probs = np.asarray(probs, dtype=float)
    m = np.asarray(mascaras, dtype=float)
    w = np.ones(probs.shape[1]) if pesos is None else np.asarray(pesos, dtype=float)
    w_efectivo = m * w  # Pesos solo de nodos disponibles
    suma = w_efectivo.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w_norm = w_efectivo / suma[:, None]  # Renormaliza entre disponibles
        if metodo == "media":
            p = (w_norm * np.nan_to_num(probs)).sum(axis=1)
        elif metodo in ("logit", "pesos"):
            p = _sigmoid((w_norm * _logit(np.nan_to_num(probs, nan=0.5))).sum(axis=1))
        else:
            raise ValueError(f"método desconocido: {metodo}")
    p[suma == 0] = np.nan
    return p


def ajustar_pesos(probs, labels, metodo="auc"):
    """Pesos por modalidad a partir de un set de validación con todas las modalidades.
    'auc': w_k = max(AUC_k - 0.5, 0) (una modalidad al azar recibe peso 0).
    Se ajusta solo en validación; el test no interviene."""
    from sklearn.metrics import roc_auc_score

    w = np.array(
        [max(roc_auc_score(labels, probs[:, k]) - 0.5, 0.0) for k in range(probs.shape[1])]
    )
    return w / w.sum() if w.sum() > 0 else np.ones(probs.shape[1]) / probs.shape[1]
