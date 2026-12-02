"""Métricas y contrastes pareados mediante bootstrap por grupos y corrección de Holm."""

import importlib.util
import sys

import numpy as np
from scipy import stats

from movifed.paths import ROOT

AQUI = ROOT / "experiments/final"
RAIZ = ROOT
N_BOOT, SEMILLA, ALFA_SIG = 2000, 20260926, 0.05
ALGS = ("centralizado", "fedavg", "fedprox")
NOMBRE_ALG = {"centralizado": "sin federar", "fedavg": "FedAvg", "fedprox": "FedProx"}


def cargar(nombre, ruta):
    s = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(s)
    sys.modules[nombre] = m
    s.loader.exec_module(m)
    return m


def auc(y, p):
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def recall(y, pred, clase=1):
    m = y == clase
    return (pred[m] == clase).mean() if m.any() else np.nan


def precision(y, pred, clase=1):
    m = pred == clase
    return (y[m] == clase).mean() if m.any() else np.nan


def ba(y, pred):
    return 0.5 * (recall(y, pred, 1) + recall(y, pred, 0))


def f1(y, pred):
    p, r = precision(y, pred, 1), recall(y, pred, 1)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def bloques_por_grupo(grupos):
    _, inv = np.unique(np.asarray(grupos).astype(str), return_inverse=True)
    orden = np.argsort(inv, kind="stable")
    return np.split(orden, np.cumsum(np.bincount(inv))[:-1])


def prueba_pareada(y, grupos, f_a, f_b, n_boot=N_BOOT, semilla=SEMILLA):
    """Bootstrap pareado por grupos de la diferencia f_b − f_a (mismas ventanas)."""
    y = np.asarray(y)
    todo = np.arange(len(y))
    bloques = bloques_por_grupo(grupos)
    rng = np.random.default_rng(semilla)
    difs = []
    for _ in range(n_boot):
        idx = np.concatenate([bloques[i] for i in rng.integers(0, len(bloques), len(bloques))])
        if y[idx].min() == y[idx].max():
            continue
        difs.append(f_b(idx) - f_a(idx))
    difs = np.array(difs)
    a, b = f_a(todo), f_b(todo)
    ee = np.nanstd(difs, ddof=1)
    return {
        "A": a,
        "B": b,
        "diferencia": b - a,
        "ic95_inf": np.nanpercentile(difs, 2.5),
        "ic95_sup": np.nanpercentile(difs, 97.5),
        "p_valor": float(2 * stats.norm.sf(abs(b - a) / ee)) if ee > 0 else np.nan,
        "n_ventanas": len(y),
        "n_grupos": len(bloques),
    }


def ic_bootstrap(y, grupos, f, n_boot=N_BOOT, semilla=SEMILLA):
    """IC 95 % percentil de una métrica, con el mismo remuestreo por grupos que prueba_pareada."""
    y = np.asarray(y)
    bloques = bloques_por_grupo(grupos)
    rng = np.random.default_rng(semilla)
    v = []
    for _ in range(n_boot):
        idx = np.concatenate([bloques[i] for i in rng.integers(0, len(bloques), len(bloques))])
        if y[idx].min() == y[idx].max():
            continue
        v.append(f(idx))
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def holm22(p):
    """Aplica Holm contando también las p NaN en el número de comparaciones."""
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    ajust = np.empty_like(p)
    acum = 0.0
    for rango, i in enumerate(orden):
        acum = max(acum, (len(p) - rango) * p[i])
        ajust[i] = min(acum, 1.0)
    return ajust


def holm(p):
    """Aplica Holm a las p finitas; asigna 1 a las comparaciones sin p definida."""
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    aj = np.ones_like(p)
    q = p[ok]
    orden = np.argsort(q)
    r = np.empty_like(q)
    acum = 0.0
    for rango, i in enumerate(orden):
        acum = max(acum, (len(q) - rango) * q[i])
        r[i] = min(acum, 1.0)
    aj[ok] = r
    return aj


def decidir(p, u):
    """Aplica la comparación p − umbral + 0.5 > 0.5 usada por este protocolo."""
    return ((np.asarray(p) - u + 0.5) > 0.5).astype(int)


METRICAS = [
    "AUC",
    "BA",
    "F1 violencia",
    "recall violencia",
    "recall no violencia",
    "precisión violencia",
    "precisión no violencia",
    "accuracy",
]


def funciones_metricas(y, p, u):
    pred = decidir(p, u)
    return {
        "AUC": lambda i: auc(y[i], p[i]),
        "BA": lambda i: ba(y[i], pred[i]),
        "F1 violencia": lambda i: f1(y[i], pred[i]),
        "recall violencia": lambda i: recall(y[i], pred[i], 1),
        "recall no violencia": lambda i: recall(y[i], pred[i], 0),
        "precisión violencia": lambda i: precision(y[i], pred[i], 1),
        "precisión no violencia": lambda i: precision(y[i], pred[i], 0),
        "accuracy": lambda i: (y[i] == pred[i]).mean(),
    }


def valores(y, p, u):
    todo = np.arange(len(y))
    return {k: f(todo) for k, f in funciones_metricas(y, p, u).items()}


def con_ic(y, g, p, u):
    """Métricas con IC 95 % (bootstrap por grupos)."""
    out = {}
    for k, f in funciones_metricas(y, p, u).items():
        out[k] = f(np.arange(len(y)))
        out[k + " IC inf"], out[k + " IC sup"] = ic_bootstrap(y, g, f)
    return out
