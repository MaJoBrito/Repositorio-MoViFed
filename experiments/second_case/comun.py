"""Datos, cliente Flower y agregación del metamodelo evidencial.

FedAvg por modalidad pondera cada bloque con las ventanas que disponen de esa entrada. FedAvg
por ejemplos se conserva como ablación.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from flwr.client import NumPyClient
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score

from movifed.paths import ROOT

AQUI = ROOT / "experiments/second_case"
EXTERNO = AQUI / "externo"

import movifed.second_case.external.config as C  # noqa: E402
from movifed.second_case.external.metamodelo import datos_oof as D  # noqa: E402
from movifed.second_case.external.metamodelo.evidencial import MetamodeloEvidencial  # noqa: E402

SALIDA = AQUI / "salida"
MANIFIESTOS = SALIDA / "manifiestos"
CORRIDAS = SALIDA / "corridas"
PREDICCIONES = SALIDA / "predicciones"
RESULTADOS = SALIDA / "resultados"
SEMILLA = 20260926  # la de MoViFed (particiones); el metamodelo es determinista
GRUPOS = list(C.GRUPOS)  # marco de 5 grupos de emoción
COD_G = {c: i for i, g in enumerate(GRUPOS) for c in C.GRUPOS[g]}


def cargar_datos():
    """Carga ventanas OOF de 60 s de las participantes incluidas en el metamodelo externo."""
    df, mods = D.dataset_victima()
    X = D.matrices(df, mods)
    return df, mods, X, df.emocion.values.astype(int), df.participante.values


def disponibilidad(X, mods, idx):
    """(len(idx), n_mods) booleano: qué modalidades tiene cada ventana."""
    return np.column_stack([np.isfinite(X[m][idx]).all(1) for m in mods])


def matriz_grupos(y):
    G = np.zeros((len(y), len(GRUPOS)))
    for i, cods in enumerate(C.GRUPOS.values()):
        G[np.isin(y, cods), i] = 1
    return G


def nuevo_meta(mods):
    return MetamodeloEvidencial({m: C.CLASES[m] for m in mods}, l2=C.L2_META, semilla=C.SEMILLA)


def bloques(meta):
    """{modalidad: slice de θ}, en el orden de `_empaquetar` de evidencial.py."""
    out, i = {}, 0
    for m, t in zip(meta.modalidades, meta._tam()):
        out[m] = slice(i, i + t)
        i += t
    return out


def theta_inicial(meta):
    return np.zeros(sum(meta._tam()))  # = th0 de su entrenar(): r = 0.5, T = 1


def fijar(meta, theta):
    meta.r, meta.T = meta._desempaquetar(np.asarray(theta, float))
    meta.entrenado = True
    return meta


def entrenar_local(meta, datos, y, theta0, iteraciones, mu=0.0, theta_ref=None):
    """Minimiza log-loss con modality dropout, L2 y término proximal opcional.
    Devuelve parámetros, pérdida sin término proximal e iteraciones realizadas."""
    meta._preparar({m: datos.get(m) for m in meta.modalidades}, matriz_grupos(y))
    ref = theta0 if theta_ref is None else theta_ref
    try:
        f = (
            (lambda th: meta._perdida(th) + 0.5 * mu * np.sum((th - ref) ** 2))
            if mu > 0
            else meta._perdida
        )
        res = minimize(
            f, np.asarray(theta0, float), method="L-BFGS-B", options={"maxiter": int(iteraciones)}
        )
        return res.x, float(meta._perdida(res.x)), int(res.nit)
    finally:
        del meta._lotes, meta._datos, meta._G


class ClienteMetamodelo(NumPyClient):
    """Un hogar: sus ventanas OOF (todas sus participantes) y un metamodelo local."""

    def __init__(self, hogar, idx, X, Y, mods):
        self.hogar, self.mods = hogar, mods
        self.datos = {m: X[m][idx] for m in mods}
        self.y = Y[idx]
        self.n_mod = {m: int(np.isfinite(self.datos[m]).all(1).sum()) for m in mods}
        self.meta = nuevo_meta(mods)

    def get_parameters(self, config):
        return [self.meta._empaquetar()]

    def fit(self, parameters, config):
        theta_g = np.asarray(parameters[0], float)
        theta, perdida, nit = entrenar_local(
            self.meta,
            self.datos,
            self.y,
            theta_g,
            config["iteraciones_locales"],
            mu=float(config.get("mu", 0.0)),
            theta_ref=theta_g,
        )
        fijar(self.meta, theta)
        metricas = {
            "loss": perdida,
            "iteraciones": nit,
            **{f"n_{m}": n for m, n in self.n_mod.items()},
        }
        return [theta], len(self.y), metricas

    def evaluate(self, parameters, config):
        fijar(self.meta, parameters[0])
        ll = perdida_disponibles(self.meta, self.datos, self.y)
        return ll, len(self.y), {}


def agregar(resultados, theta_global, meta, ponderacion="modalidad"):
    """resultados: [(θ_k, n_k, métricas_k)]. 'modalidad' = FedAvg por bloque de modalidad (ver docstring);
    'ejemplos' = FedAvg clásico de Flower (todo θ ponderado por el total de ventanas del hogar)."""
    thetas = np.array([np.asarray(p[0], float) for p, _, _ in resultados])
    if ponderacion == "ejemplos":
        w = np.array([n for _, n, _ in resultados], float)
        return (w[:, None] * thetas).sum(0) / w.sum()
    nuevo = np.array(theta_global, float, copy=True)
    for m, sl in bloques(meta).items():
        w = np.array([met[f"n_{m}"] for _, _, met in resultados], float)
        if w.sum() > 0:  # si nadie tiene la modalidad, su bloque no cambia
            nuevo[sl] = (w[:, None] * thetas[:, sl]).sum(0) / w.sum()
    return nuevo


def combos(mods):
    return [c for k in range(1, len(mods) + 1) for c in combinations(mods, k)]


def predecir_combinaciones(meta, X, mods, idx):
    """Predicciones sobre las ventanas idx para cada combinación de modalidades (como su entrenamiento) y
    para 'disponibles' (cada ventana con TODAS las modalidades que tiene: el caso real del hogar).
    Devuelve lista de (combinación, filas, p (n,5), u, K)."""
    out = []
    disp = disponibilidad(X, mods, idx)
    for c in combos(mods):
        sel = idx[disp[:, [mods.index(m) for m in c]].all(1)]
        if len(sel):
            o = meta.predecir({m: X[m][sel] for m in c})
            out.append(("+".join(c), sel, o["p9"], o["u"], o["K"]))
    for patron in {tuple(f) for f in disp}:
        if not any(patron):
            continue
        sel = idx[(disp == patron).all(1)]
        o = meta.predecir({m: X[m][sel] for m, ok in zip(mods, patron) if ok})
        out.append(("disponibles", sel, o["p9"], o["u"], o["K"]))
    return out


def perdida_disponibles(meta, datos, y):
    """Log-loss del grupo real usando, en cada ventana, todas sus modalidades disponibles."""
    mods = list(datos)
    disp = np.column_stack([np.isfinite(datos[m]).all(1) for m in mods])
    G, ll, n = matriz_grupos(y), 0.0, 0
    for patron in {tuple(f) for f in disp}:
        if not any(patron):
            continue
        sel = np.where((disp == patron).all(1))[0]
        p = meta.predecir({m: datos[m][sel] for m, ok in zip(mods, patron) if ok})["p9"]
        ll -= np.log(np.clip((p * G[sel]).sum(1), 1e-9, 1)).sum()
        n += len(sel)
    return float(ll / max(n, 1))


def metricas(p, y):
    """F1 macro, balanced accuracy y log-loss del grupo según el protocolo externo."""
    yg = np.array([COD_G[c] for c in y])
    pred = p.argmax(1)
    return {
        "n": int(len(y)),
        "F1_macro_5grupos": float(
            f1_score(yg, pred, average="macro", labels=range(len(GRUPOS)), zero_division=0)
        ),
        "bal_acc_5grupos": float(balanced_accuracy_score(yg, pred)),
        "logloss_grupos": float(-np.mean(np.log(np.clip(p[np.arange(len(y)), yg], 1e-9, 1)))),
    }


def filas_prediccion(salidas, Y, P, **etiquetas):
    """Salidas de predecir_combinaciones → DataFrame largo (una fila por ventana y combinación)."""
    partes = []
    for comb, sel, p, u, K in salidas:
        d = pd.DataFrame(
            {
                "combinacion": comb,
                "fila": sel,
                "participante": P[sel],
                "emocion": Y[sel],
                "u": u,
                "K_conflicto": K,
                **{f"p{k}": p[:, k] for k in range(p.shape[1])},
            }
        )
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)
    for k, v in reversed(list(etiquetas.items())):
        d.insert(0, k, v)
    return d
