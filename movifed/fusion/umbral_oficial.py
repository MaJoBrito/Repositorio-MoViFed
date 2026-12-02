"""Selecciona el umbral de máxima balanced accuracy en validación.

La rejilla y la regla de desempate son fijas; el test no interviene en esta función.
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score

CANDIDATOS = np.linspace(0.05, 0.95, 181)  # 0.050, 0.055, ..., 0.950 (fijo)


def curva_ba(p, y, candidatos=CANDIDATOS):
    """BA de cada umbral candidato sobre (p, y). Sirve para elegir (en val) y para graficar."""
    p, y = np.asarray(p, dtype=float), np.asarray(y).astype(int)
    return np.array([balanced_accuracy_score(y, (p > u).astype(int)) for u in candidatos])


def umbral_optimo_ba(p_val, y_val, candidatos=CANDIDATOS):
    """Umbral oficial: el candidato con mayor BA en validación (el más bajo si hay empate)."""
    y_val = np.asarray(y_val).astype(int)
    if len(np.unique(y_val)) < 2:
        raise ValueError("La validación necesita ejemplos de las dos clases para elegir el umbral.")
    return float(candidatos[int(np.argmax(curva_ba(p_val, y_val, candidatos)))])


def decidir(p, umbral):
    """Decisión Fight (1) / NonFight (0): p > umbral."""
    return (np.asarray(p, dtype=float) > umbral).astype(int)
