"""Estima riesgo con anomalía de Mahalanobis, dirección emocional y calibración logística.

La entrada opcional z debe proporcionarse si se utiliza el modo personal.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import movifed.second_case.external.config as C

ALTO = ["Miedo/Nervios", "Enojo"]


def prob_grupos(p):
    """p: (N, 5) probabilidades sobre el marco de 5 grupos → {grupo: (N,)}."""
    p = np.atleast_2d(p)
    return {g: p[:, i] for i, g in enumerate(C.MARCO)}


def direccion(p9):
    g = prob_grupos(p9)
    pa = sum(g[k] for k in ALTO)
    return np.log(pa + 1e-4) - np.log(1 - pa + 1e-4)


def caracteristicas(p9, u, K):
    g = prob_grupos(p9)
    return np.column_stack(
        [np.log(g[k] + 1e-4) for k in C.GRUPOS] + [np.atleast_1d(u), np.atleast_1d(K)]
    )


def nivel_semaforo(p, umbrales):
    p = np.atleast_1d(np.asarray(p, float))
    return np.where(p < umbrales[0], 0, np.where(p < umbrales[1], 1, 2))


def elegir_umbrales(p, riesgo):
    mejor, umb = -1.0, (0.33, 0.66)
    grid = np.linspace(0.05, 0.95, 37)
    for i, a in enumerate(grid):
        for b in grid[i + 1 :]:
            f = f1_score(
                riesgo,
                nivel_semaforo(p, (a, b)),
                average="macro",
                labels=[0, 1, 2],
                zero_division=0,
            )
            if f > mejor:
                mejor, umb = f, (float(a), float(b))
    return umb


class DetectorRiesgo:
    """modo: "anomalia+direccion" (propuesto) · "anomalia" (solo Mahalanobis) · "+personal" añade z personal."""

    def __init__(self, modo="anomalia+direccion"):
        self.modo = modo
        self.cov = self.cal = None
        self.umbrales = (0.33, 0.66)

    def _F(self, p9, u, K, z=None):
        a = np.sqrt(np.maximum(self.cov.mahalanobis(caracteristicas(p9, u, K)), 0))
        cols = [a] if self.modo == "anomalia" else [a, direccion(p9)]
        if self.modo.endswith("+personal"):
            cols.append(np.zeros_like(a) if z is None else np.asarray(z, float))
        return np.column_stack(cols)

    def entrenar(self, p9, u, K, riesgo, z=None):
        riesgo = np.asarray(riesgo, float)
        ok = ~np.isnan(riesgo)
        p9, u, K, r = p9[ok], u[ok], K[ok], riesgo[ok].astype(int)
        z = None if z is None else np.asarray(z, float)[ok]
        self.cov = LedoitWolf().fit(caracteristicas(p9, u, K)[r == 0])
        self.cal = LogisticRegression(class_weight="balanced").fit(self._F(p9, u, K, z), r == 2)
        self.umbrales = elegir_umbrales(self.probabilidad(p9, u, K, z), r)
        return self

    def probabilidad(self, p9, u, K, z=None):
        return self.cal.predict_proba(
            self._F(np.atleast_2d(p9), np.atleast_1d(u), np.atleast_1d(K), z)
        )[:, 1]

    def nivel(self, p):
        return nivel_semaforo(p, self.umbrales)


def p_riesgo_simple(p9):
    """Línea base: suma de P(Nervioso, Miedo, Enojo)."""
    return np.atleast_2d(p9)[
        :, [i for i, g in enumerate(C.MARCO) if C.RIESGO_POR_GRUPO[g] == 2]
    ].sum(1)
