"""Calibración por disponibilidad, umbrales de costo y acumulación CUSUM del semáforo externo."""

from __future__ import annotations

import numpy as np

import movifed.second_case.external.config as C

MODS = (
    "audio",
    "fisiologico",
    "video",
)  # modalidades con salidas LOSO (el texto no se entrena con actores)


def clave(modalidades) -> str:
    """Modalidades activas → clave de combinación ("audio+video"). El texto no cambia la clave."""
    return "+".join(m for m in MODS if m in set(modalidades))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigm(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def umbrales_costo(c_fn=None, c_fp=None, c_duda=None):
    """(verde_hasta, rojo_desde) sobre la probabilidad calibrada, por la regla de Chow con costos asimétricos."""
    c_fn = c_fn or C.COSTO_FN
    c_fp = c_fp or C.COSTO_FP
    c_duda = c_duda if c_duda is not None else C.COSTO_DUDA
    return float(c_duda / c_fn), float(1 - c_duda / c_fp)


def ece(q, y, n_bins=10):
    """Error de calibración esperado (Guo et al., 2017): |frecuencia observada − probabilidad| promediado por bins."""
    q, y = np.asarray(q, float), np.asarray(y, float)
    b = np.minimum((q * n_bins).astype(int), n_bins - 1)
    return float(
        sum(
            abs(y[b == k].mean() - q[b == k].mean()) * (b == k).mean()
            for k in range(n_bins)
            if (b == k).any()
        )
    )


class UmbralesDinamicos:
    """Calibradores de Platt por combinación de modalidades + umbrales de costo fijos sobre la probabilidad calibrada."""

    def __init__(self, c_fn=None, c_fp=None, c_duda=None):
        self.umbrales = umbrales_costo(c_fn, c_fp, c_duda)
        self.calibradores: dict[str, tuple[float, float]] = {}
        self.ece_antes: dict[str, float] = {}
        self.ece_despues: dict[str, float] = {}

    def entrenar(self, p, riesgo, combinacion):
        from sklearn.linear_model import LogisticRegression

        p, riesgo, combinacion = (
            np.asarray(p, float),
            np.asarray(riesgo, float),
            np.asarray(combinacion),
        )
        ok = ~np.isnan(riesgo)
        for cb in np.unique(combinacion[ok]):
            m = ok & (combinacion == cb)
            x, y = logit(p[m])[:, None], (riesgo[m] == 2)
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
            self.calibradores[str(cb)] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
            self.ece_antes[str(cb)] = ece(p[m], y)
            self.ece_despues[str(cb)] = ece(self.calibrar(p[m], cb.split("+")), y)
        return self

    def calibrar(self, p, modalidades):
        """Probabilidad cruda del detector → P(riesgo alto) calibrada para esas modalidades (solo texto: sin cambio)."""
        k = clave(modalidades)
        if k not in self.calibradores:
            return np.asarray(p, float)
        a, b = self.calibradores[k]
        return sigm(a * logit(p) + b)

    def base(self, modalidades=None):
        return self.umbrales

    def con_contexto(self, umbrales, s):
        s = float(max(s, 0.0))
        return tuple(float(sigm(logit(u) - s)) for u in umbrales), s

    def tabla(self):
        return [
            {
                "combinacion": k,
                "pendiente_a": round(a, 3),
                "intercepto_b": round(b, 3),
                "ECE_antes": round(self.ece_antes[k], 3),
                "ECE_despues": round(self.ece_despues[k], 3),
            }
            for k, (a, b) in sorted(
                self.calibradores.items(), key=lambda kv: (kv[0].count("+"), kv[0])
            )
        ]


class Cusum:
    """CUSUM unilateral (Page, 1954) sobre el z de la línea base personal: S = max(0, S + z − k); alarma si S > h.
    Después de cada alarma se reinicia en 0."""

    def __init__(self, k=None, h=None):
        self.k, self.h = k if k is not None else C.CUSUM_K, h if h is not None else C.CUSUM_H
        self.S, self.alarma = 0.0, False

    def actualizar(self, z):
        if self.alarma:  # tras una señal el CUSUM se reinicia (Montgomery, 2009):
            self.S = 0.0  # cada alarma es un cambio nuevo, no un acumulado eterno
        self.S = max(0.0, self.S + float(z) - self.k)
        self.alarma = self.S > self.h
        return self.alarma

    def reiniciar(self):
        self.S, self.alarma = 0.0, False
