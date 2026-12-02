"""Evalúa el semáforo de riesgo federado del segundo caso de aplicación.

Se conservan la estimación de covarianza, la calibración logística y los métodos de agregación
del protocolo.
"""

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from flwr.client import NumPyClient
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from movifed.paths import ROOT

AQUI = ROOT / "experiments/second_case"
import movifed.second_case.external.config as C  # noqa: E402
from movifed.second_case.external.metamodelo import datos_oof as D  # noqa: E402
from movifed.second_case.external.metamodelo.riesgo import (
    DetectorRiesgo,
    caracteristicas,
    nivel_semaforo,
)  # noqa: E402
from movifed.second_case.external.metamodelo.umbrales import UmbralesDinamicos, logit  # noqa: E402

SALIDA = AQUI / "salida"
PRED_META = SALIDA / "predicciones"
MANIFIESTOS = SALIDA / "manifiestos"
PCOLS = [f"p{k}" for k in range(len(C.MARCO))]
C_LOGISTICA = 1.0  # LogisticRegression() de su DetectorRiesgo
C_PLATT = 1e6  # LogisticRegression(C=1e6) de su UmbralesDinamicos
T0 = time.time()


def log(msg):
    print(f"[{datetime.now():%H:%M:%S} +{time.time() - T0:6.0f}s] {msg}", flush=True)


class Datos:
    """Salidas del metamodelo de una corrida de 02_ (una fila por ventana y combinación) + lo que necesita el detector."""

    def __init__(self, fuente, patron_de_fila):
        d = pd.read_csv(PRED_META / f"{fuente}.csv", dtype={"participante": str})
        d = d[d.hogar_local.isna()] if "hogar_local" in d else d
        d = d.reset_index(drop=True)
        d["riesgo"] = d.emocion.map(C.RIESGO_POR_EMOCION).astype(int)
        # clave de calibración: la combinación; en "disponibles", el patrón real de modalidades de la ventana
        d["clave"] = np.where(
            d.combinacion == "disponibles", patron_de_fila[d.fila.to_numpy()], d.combinacion
        )
        self.d = d
        self.p9 = d[PCOLS].to_numpy(float)
        self.u, self.K = d.u.to_numpy(float), d.K_conflicto.to_numpy(float)
        self.r = d.riesgo.to_numpy()
        self.part = d.participante.to_numpy()
        self.comb = d.combinacion.to_numpy()
        self.clave = d.clave.to_numpy()
        self.X = caracteristicas(self.p9, self.u, self.K)  # entrada de Ledoit-Wolf (7 columnas)
        self.entreno = (
            self.comb != "disponibles"
        )  # El detector utiliza todas las combinaciones de modalidades.

    def filas(self, participantes, solo_entreno=True):
        m = np.isin(self.part, list(participantes))
        return np.where(m & self.entreno)[0] if solo_entreno else np.where(m)[0]


def patrones():
    """Patrón real de modalidades de cada ventana (fila de dataset_victima) → "audio+fisiologico+video", etc."""
    df, mods = D.dataset_victima()
    disp = df[[f"{m}__disponible" for m in mods]].to_numpy().astype(bool)
    return np.array(["+".join(m for m, ok in zip(mods, f) if ok) for f in disp])


def hogares_del_pliegue(man, prueba):
    """{hogar: participantes} sin la participante de prueba (un hogar que queda vacío desaparece)."""
    return {h: list(g.participante) for h, g in man[man.participante != prueba].groupby("hogar")}


def estadisticos_lw(X):
    s2 = (X**2).sum(1)
    return {
        "n": len(X),
        "Sx": X.sum(0),
        "Sxx": X.T @ X,
        "S3": (s2[:, None] * X).sum(0),
        "S4": float((s2**2).sum()),
    }


def ledoit_wolf_desde(stats):
    """Suma de estadísticos de los hogares → (media, covarianza contraída, contracción), igual a sklearn.LedoitWolf
    (assume_centered=False) sobre los datos juntos."""
    n = sum(s["n"] for s in stats)
    Sx, Sxx = sum(s["Sx"] for s in stats), sum(s["Sxx"] for s in stats)
    S3, S4 = sum(s["S3"] for s in stats), sum(s["S4"] for s in stats)
    d = len(Sx)
    mu = Sx / n
    S = Sxx / n - np.outer(mu, mu)  # covarianza empírica (ddof = 0)
    m2 = mu @ mu  # Σ‖x − μ‖⁴ desde los momentos
    suma4 = (
        S4
        - 4 * mu @ S3
        + 4 * np.sum(Sxx * np.outer(mu, mu))
        + 2 * m2 * np.trace(Sxx)
        - 4 * m2 * (mu @ Sx)
        + n * m2**2
    )
    beta = (suma4 - n * np.sum(S * S)) / n**2  # Σ‖x xᵀ − S‖²_F / n²
    m = np.trace(S) / d
    delta = np.sum((S - m * np.eye(d)) ** 2)
    contraccion = min(beta, delta) / delta
    return mu, (1 - contraccion) * S + contraccion * m * np.eye(d), float(contraccion)


def detector_con(mu, cov, coef=None, intercepto=None):
    """Construye DetectorRiesgo con los parámetros del protocolo externo."""
    det = DetectorRiesgo("anomalia+direccion")
    lw = LedoitWolf()
    lw.location_, lw.covariance_, lw.precision_ = mu, cov, np.linalg.pinv(cov)
    det.cov = lw
    if coef is not None:
        det.cal = calibrador_logistico(coef, intercepto)
    return det


def calibrador_logistico(coef, intercepto):
    lr = LogisticRegression()
    lr.classes_ = np.array([False, True])
    lr.coef_, lr.intercept_ = (
        np.atleast_2d(np.asarray(coef, float)),
        np.atleast_1d(float(intercepto)),
    )
    lr.n_features_in_ = lr.coef_.shape[1]
    return lr


def objetivo_logistico(beta, F, y, w, reg):
    """Σ w_i·ll_i + reg·‖coef‖²/2 (intercepto sin penalizar, como sklearn) y su gradiente."""
    z = F @ beta[:-1] + beta[-1]
    f = float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * reg * beta[:-1] @ beta[:-1])
    gz = w * (expit(z) - y)
    return f, np.r_[F.T @ gz + reg * beta[:-1], gz.sum()]


def hessiana_logistica(beta, F, w, reg):
    Ft = np.column_stack([F, np.ones(len(F))])
    s = expit(Ft @ beta)
    H = (Ft * (w * s * (1 - s))[:, None]).T @ Ft
    H[:-1, :-1] += reg * np.eye(len(beta) - 1)
    return H


def optimo_logistico(F, y, w, C_reg):
    """Óptimo del mismo objetivo con los datos juntos (diagnóstico: brecha de la agregación)."""
    res = minimize(
        objetivo_logistico,
        np.zeros(F.shape[1] + 1),
        args=(F, y, w, 1 / C_reg),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "gtol": 1e-10},
    )
    return res.x, res.fun / w.sum()


class ClienteSemaforo(NumPyClient):
    """Un hogar: sus filas de salidas del metamodelo (todas sus participantes). Nada de esto sale del hogar:
    solo sumas, gradientes/hessianas o parámetros, según la fase."""

    def __init__(self, hogar, A, filas):
        self.hogar, self.A, self.ix = hogar, A, filas
        self.alto = (A.r[filas] == 2).astype(float)
        self.F = self.p_oof = None

    def get_parameters(self, config):
        return []

    def _logistica(self, beta, F, y, w, reg, config):
        if config["agregacion"] == "newton":
            f, g = objetivo_logistico(beta, F, y, w, reg)
            return [np.array([f]), g, hessiana_logistica(beta, F, w, reg)]
        res = minimize(
            objetivo_logistico,
            beta,
            args=(F, y, w, reg),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(config["iteraciones_locales"])},
        )
        return [res.x]

    def fit(self, parameters, config):
        A, ix, fase = self.A, self.ix, config["fase"]
        if fase == "estadisticos":
            s = estadisticos_lw(A.X[ix][A.r[ix] == 0])
            return (
                [
                    np.array([s["n"]]),
                    s["Sx"],
                    s["Sxx"],
                    s["S3"],
                    np.array([s["S4"]]),
                    np.array([self.alto.sum(), len(ix)]),
                ],
                len(ix),
                {},
            )
        if fase == "perfil":
            mu, cov = parameters
            self.F = detector_con(mu, cov)._F(A.p9[ix], A.u[ix], A.K[ix])
            return [], len(ix), {}
        if fase == "logistica":
            w = np.where(self.alto == 1, config["peso_alto"], config["peso_bajo"])
            reg = (w.sum() / config["S"]) / C_LOGISTICA
            return (
                self._logistica(parameters[0], self.F, self.alto, w, reg, config),
                len(ix),
                {"peso": float(w.sum())},
            )
        if fase == "oof":
            mu, cov, beta = parameters
            self.p_oof = detector_con(mu, cov, beta[:-1], beta[-1]).probabilidad(
                A.p9[ix], A.u[ix], A.K[ix]
            )
            cb, n = np.unique(A.comb[ix], return_counts=True)
            return [], len(ix), {f"n_{c}": int(k) for c, k in zip(cb, n)}
        if fase == "platt":
            m = A.comb[ix] == config["combinacion"]
            if not m.any():  # solo en la ablación clásica: devuelve el global
                return [parameters[0]], len(ix), {"n_c": 0}
            reg = (m.sum() / config["n_total"]) / C_PLATT
            out = self._logistica(
                parameters[0],
                logit(self.p_oof[m])[:, None],
                self.alto[m],
                np.ones(m.sum()),
                reg,
                config,
            )
            return out, len(ix), {"n_c": int(m.sum())}
        raise ValueError(fase)

    def evaluate(self, parameters, config):
        """Diagnóstico (no es parte del protocolo): objetivo local de la logística del detector en el β global."""
        w = np.where(self.alto == 1, config["peso_alto"], config["peso_bajo"])
        f, _ = objetivo_logistico(
            parameters[0], self.F, self.alto, w, (w.sum() / config["S"]) / C_LOGISTICA
        )
        return f, len(self.ix), {}


class Canal:
    """Ida y vuelta de un mensaje serializado por Flower (FitIns/FitRes en un solo proceso) y cuenta de bytes."""

    def __init__(self):
        self.bajada = self.subida = 0
        self.por_fase = {}

    @staticmethod
    def _serializar(arreglos):
        p = ndarrays_to_parameters([np.asarray(a, float) for a in arreglos])
        return p, sum(len(t) for t in p.tensors)

    def fit(self, cliente, arreglos, config):
        ins, b_in = self._serializar(arreglos)
        res, n, met = cliente.fit(parameters_to_ndarrays(ins), config)
        out, b_out = self._serializar(res)
        self.bajada, self.subida = self.bajada + b_in, self.subida + b_out
        clave = config["fase"] + (
            ""
            if config["fase"] in ("estadisticos", "perfil", "oof")
            else f"_{config['agregacion']}"
        )
        self.por_fase.setdefault(clave, {"bajada": b_in, "subida": b_out})
        return parameters_to_ndarrays(out), n, met


def agregar_logistica(canal, clientes, beta0, config, rondas, pesos=None, diagnostico=None):
    """Bucle de rondas del servidor para una regresión logística federada (la del detector o una de Platt).
    Newton: suma (f, ∇f, ∇²f) de los hogares y da el paso; si el objetivo sube, medio paso desde el β anterior.
    FedAvg: promedio de los β locales ponderado por `pesos(métricas, n)` (por defecto, la métrica "peso").
    Devuelve (β, historial del objetivo global normalizado por ronda)."""
    beta, hist = np.asarray(beta0, float), []
    if config["agregacion"] == "newton":
        previo, f_previo, paso = None, np.inf, None
        for _ in range(rondas):
            f, g, H, S = 0.0, np.zeros_like(beta), np.zeros((len(beta), len(beta))), 0.0
            for c in clientes:
                (fh, gh, Hh), _, met = canal.fit(c, [beta], config)
                f, g, H, S = (
                    f + float(fh[0]),
                    g + gh,
                    H + Hh,
                    S + met.get("peso", met.get("n_c", 0)),
                )
            hist.append(f / S)
            if f > f_previo and previo is not None:  # amortiguar
                paso = paso / 2
                beta = previo + paso
                continue
            if np.abs(g).max() / S < 1e-10:
                break
            previo, f_previo = beta, f
            paso = -np.linalg.solve(H + 1e-12 * np.eye(len(beta)), g)
            beta = beta + paso
        return beta, hist
    pesos = pesos or (lambda met, n: met["peso"])
    for _ in range(rondas):
        locales, w = [], []
        for c in clientes:
            (bh,), n, met = canal.fit(c, [beta], config)
            locales.append(bh)
            w.append(pesos(met, n))
        beta = np.average(locales, axis=0, weights=w)
        if diagnostico:
            hist.append(diagnostico(beta))
    return beta, hist


def detector_federado(canal, clientes, a, A=None):
    """Ronda de estadísticos → Ledoit-Wolf global → perfil a los hogares → logística federada.
    Con A (datos de la simulación) añade la comprobación frente a los datos juntos y el historial."""
    res = [canal.fit(c, [], {"fase": "estadisticos"})[0] for c in clientes]
    stats = [
        {"n": int(r[0][0]), "Sx": r[1], "Sxx": r[2], "S3": r[3], "S4": float(r[4][0])} for r in res
    ]
    n_alto, n_tot = sum(float(r[5][0]) for r in res), sum(float(r[5][1]) for r in res)
    mu, cov, contraccion = ledoit_wolf_desde(stats)
    for c in clientes:
        canal.fit(c, [mu, cov], {"fase": "perfil"})
    cfg = {
        "fase": "logistica",
        "agregacion": a.agregacion,
        "iteraciones_locales": a.iter_locales,
        "S": n_tot,
        "peso_alto": n_tot / (2 * n_alto),
        "peso_bajo": n_tot / (2 * (n_tot - n_alto)),
    }  # class_weight="balanced"
    diag = None
    if A is not None and a.agregacion == "fedavg":
        diag = lambda b: sum(c.evaluate([b], cfg)[0] for c in clientes) / n_tot  # noqa: E731
    beta, hist = agregar_logistica(canal, clientes, np.zeros(3), cfg, a.rondas, diagnostico=diag)
    det = detector_con(mu, cov, beta[:-1], beta[-1])
    info = {"contraccion_lw": contraccion, "beta": beta.tolist()}
    if A is not None:
        todas = np.concatenate([c.ix for c in clientes])
        lw = LedoitWolf().fit(A.X[todas][A.r[todas] == 0])
        F = np.vstack([c.F for c in clientes])
        y = np.concatenate([c.alto for c in clientes])
        b_opt, f_opt = optimo_logistico(
            F, y, np.where(y == 1, cfg["peso_alto"], cfg["peso_bajo"]), C_LOGISTICA
        )
        info.update(
            contraccion_lw_juntos=float(lw.shrinkage_),
            max_dif_cov_lw=float(np.abs(lw.covariance_ - cov).max()),
            max_dif_media_lw=float(np.abs(lw.location_ - mu).max()),
            beta_optimo_juntos=b_opt.tolist(),
            objetivo_optimo=float(f_opt),
            historial_objetivo=hist,
        )
    return det, beta, info


def platt_federado(canal, clientes, conteos, a, clasico=False):
    """conteos: {hogar: {combinación: filas}} (informados en la fase oof). Una federación por combinación."""
    umb = UmbralesDinamicos()
    for cb in sorted({k for n in conteos.values() for k in n}):
        tienen = [c for c in clientes if conteos[c.hogar].get(cb, 0) > 0]
        cfg = {
            "fase": "platt",
            "combinacion": cb,
            "n_total": sum(conteos[c.hogar].get(cb, 0) for c in clientes),
            "agregacion": "fedavg" if clasico else a.agregacion,
            "iteraciones_locales": a.iter_locales,
        }
        if clasico:  # FedAvg clásico: participan todos; pesa el total de filas del hogar
            beta, _ = agregar_logistica(
                canal, clientes, np.array([1.0, 0.0]), cfg, a.rondas, pesos=lambda met, n: n
            )
        else:
            beta, _ = agregar_logistica(
                canal, tienen, np.array([1.0, 0.0]), cfg, a.rondas, pesos=lambda met, n: met["n_c"]
            )
        umb.calibradores[cb] = (float(beta[0]), float(beta[1]))
    return umb


def predecir(A, det, umb, filas):
    """Devuelve p del detector, q calibrada por disponibilidad y el nivel del semáforo."""
    p = det.probabilidad(A.p9[filas], A.u[filas], A.K[filas])
    q = np.empty_like(p)
    for k in np.unique(A.clave[filas]):
        m = A.clave[filas] == k
        q[m] = umb.calibrar(p[m], k.split("+"))
    return p, q, nivel_semaforo(q, umb.umbrales)


def filas_salida(A, filas, p, q, nivel, **etiquetas):
    d = A.d.iloc[filas][
        ["participante", "fila", "combinacion", "clave", "emocion", "riesgo"]
    ].copy()
    d["p_detector"], d["q"], d["nivel"] = p, q, nivel
    for k, v in reversed(list(etiquetas.items())):
        d.insert(0, k, v)
    return d


def correr(nombre, metodo, fuente, K, A, a):
    man = pd.read_csv(MANIFIESTOS / f"hogares_K{K}.csv", dtype={"participante": str})
    pliegues = sorted(np.unique(A.part))[: a.pliegues] if a.pliegues else sorted(np.unique(A.part))
    preds, info, por_fase = [], [], {}
    for s in pliegues:
        t = time.time()
        hog = hogares_del_pliegue(man, s)
        te = A.filas([s], solo_entreno=False)
        reg = {"participante_prueba": s, "hogares": hog}
        if metodo == "centralizado":
            tr_part = [p for ps in hog.values() for p in ps]
            tr = A.filas(tr_part)
            det = DetectorRiesgo("anomalia+direccion").entrenar(A.p9[tr], A.u[tr], A.K[tr], A.r[tr])
            p_oof = np.empty(len(tr))
            for j in tr_part:  # LOSO interno por participante
                m = A.part[tr] == j
                ix = tr[~m]
                dj = DetectorRiesgo("anomalia+direccion").entrenar(
                    A.p9[ix], A.u[ix], A.K[ix], A.r[ix]
                )
                p_oof[m] = dj.probabilidad(A.p9[tr[m]], A.u[tr[m]], A.K[tr[m]])
            umb = UmbralesDinamicos().entrenar(p_oof, A.r[tr], A.comb[tr])
            p, q, nv = predecir(A, det, umb, te)
            preds.append(
                filas_salida(
                    A,
                    te,
                    p,
                    q,
                    nv,
                    corrida=nombre,
                    metodo=metodo,
                    K=K,
                    participante_prueba=s,
                    hogar_local="",
                )
            )
            reg.update(
                contraccion_lw=float(det.cov.shrinkage_),
                beta=[*det.cal.coef_[0].tolist(), float(det.cal.intercept_[0])],
                platt=umb.calibradores,
            )
        elif metodo == "local":
            reg["hogares_local"] = {}
            for h, ps in hog.items():
                ix = A.filas(ps)
                if (A.r[ix] == 2).sum() == 0 or (A.r[ix] == 0).sum() < 10:
                    continue
                det = DetectorRiesgo("anomalia+direccion").entrenar(
                    A.p9[ix], A.u[ix], A.K[ix], A.r[ix]
                )
                umb = UmbralesDinamicos().entrenar(
                    det.probabilidad(A.p9[ix], A.u[ix], A.K[ix]), A.r[ix], A.comb[ix]
                )
                mods_h = {m for c in np.unique(A.comb[ix]) for m in c.split("+")}
                te_h = te[[set(k.split("+")) <= mods_h for k in A.clave[te]]]
                if len(te_h):
                    p, q, nv = predecir(A, det, umb, te_h)
                    preds.append(
                        filas_salida(
                            A,
                            te_h,
                            p,
                            q,
                            nv,
                            corrida=nombre,
                            metodo=metodo,
                            K=K,
                            participante_prueba=s,
                            hogar_local=h,
                        )
                    )
                reg["hogares_local"][h] = sorted(mods_h)
        else:
            clientes = [ClienteSemaforo(h, A, A.filas(ps)) for h, ps in hog.items()]
            canal = Canal()
            det, _, info_det = detector_federado(canal, clientes, a, A=A)
            principal = {"bajada": canal.bajada, "subida": canal.subida}
            conteos = {}
            for c in clientes:  # fuera de muestra: un detector sin cada hogar
                otros = [o for o in clientes if o is not c]
                dh, b_h, _ = detector_federado(canal, otros, a)
                _, _, met = canal.fit(
                    c, [dh.cov.location_, dh.cov.covariance_, b_h], {"fase": "oof"}
                )
                conteos[c.hogar] = {k[2:]: v for k, v in met.items()}
            umb = platt_federado(canal, clientes, conteos, a, clasico=metodo == "platt_clasico")
            p, q, nv = predecir(A, det, umb, te)
            preds.append(
                filas_salida(
                    A,
                    te,
                    p,
                    q,
                    nv,
                    corrida=nombre,
                    metodo=metodo,
                    K=K,
                    participante_prueba=s,
                    hogar_local="",
                )
            )
            reg.update(
                info_det,
                platt=umb.calibradores,
                bytes_detector_principal=principal,
                bytes_total={"bajada": canal.bajada, "subida": canal.subida},
            )
            por_fase.update(canal.por_fase)
        reg["segundos"] = round(time.time() - t, 2)
        info.append(reg)
        log(f"  {nombre} pliegue {s}: {len(hog)} hogares, {reg['segundos']:.1f} s")
    return pd.concat(preds, ignore_index=True), {
        "corrida": nombre,
        "metodo": metodo,
        "metamodelo": fuente,
        "K": K,
        "agregacion": None
        if metodo in ("centralizado", "local")
        else ("fedavg" if metodo == "platt_clasico" else a.agregacion),
        "rondas": a.rondas,
        "iteraciones_locales": a.iter_locales,
        "umbrales": list(UmbralesDinamicos().umbrales),
        "bytes_por_mensaje_flower": por_fase,
        "pliegues": info,
        "creado": datetime.now().isoformat(timespec="seconds"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[15, 5, 3])
    ap.add_argument(
        "--agregacion",
        choices=["newton", "fedavg"],
        default="newton",
        help="logística y Platt: Newton federado (exacto) o FedAvg (ablación; sufijo _fedavg)",
    )
    ap.add_argument(
        "--rondas", type=int, default=50, help="máximo; Newton se detiene antes al converger"
    )
    ap.add_argument("--iter-locales", type=int, default=5, help="solo FedAvg")
    ap.add_argument(
        "--pliegues", type=int, default=0, help="0 = los 15; >0 = solo los primeros n (pruebas)"
    )
    ap.add_argument(
        "--prueba",
        action="store_true",
        help="humo: 2 pliegues, 3 rondas, en salida/prueba/semaforo/",
    )
    a = ap.parse_args()
    # Platt local (un hogar) puede separar perfectamente: su sigm() satura a 0/1 con overflow inofensivo
    np.seterr(over="ignore")
    base = SALIDA / "prueba" / "semaforo" if a.prueba else SALIDA / "semaforo"
    if a.prueba:
        a.pliegues, a.rondas = 2, 3
    (base / "predicciones").mkdir(parents=True, exist_ok=True)
    (base / "corridas").mkdir(parents=True, exist_ok=True)

    pat = patrones()
    datos = {}
    suf = "" if a.agregacion == "newton" else "_fedavg"
    plan = [("centralizado", "centralizado", "centralizado", max(a.K))]
    for K in a.K:
        plan.append((f"semfed_K{K}{suf}", "federado", "centralizado", K))
        plan.append((f"e2e_K{K}{suf}", "federado", f"fedavg_K{K}_R50_E5", K))
    if 15 in a.K and a.agregacion == "fedavg":
        plan.append(("e2e_K15_fedavg_platt_clasico", "platt_clasico", "fedavg_K15_R50_E5", 15))
    plan += [(f"local_K{K}", "local", "centralizado", K) for K in a.K]
    for nombre, metodo, fuente, K in plan:
        destino = base / "predicciones" / f"{nombre}.csv"
        if destino.exists():
            log(f"{nombre}: ya existe, se salta")
            continue
        if fuente not in datos:
            datos[fuente] = Datos(fuente, pat)
        log(f"{nombre}: empieza (metamodelo {fuente})")
        pred, info = correr(nombre, metodo, fuente, K, datos[fuente], a)
        pred.to_csv(destino, index=False)
        (base / "corridas" / f"{nombre}.json").write_text(
            json.dumps(info, indent=1, ensure_ascii=False, default=float), encoding="utf-8"
        )
        log(f"{nombre}: guardado")
    log("Terminado.")


if __name__ == "__main__":
    main()
