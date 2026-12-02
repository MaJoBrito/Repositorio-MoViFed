"""Simula PoseTCN con heterogeneidad Dirichlet, modalidades incompletas y desconexiones.

Conserva ventanas, semillas y criterio de selección por validación de los modelos de referencia.
"""

import argparse
import ctypes
import json
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/federated/pose"
RAIZ = ROOT

import movifed.modalities.video.esqueletos as E  # noqa: E402
import experiments.baseline.pose.paso4_entrenar as P4  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402

F, modelos = P4.F, P4.modelos

SALIDA = AQUI / "salida"
CORRIDAS = SALIDA / "corridas"
METRICAS = SALIDA / "metricas"
LOCAL = CACHE_ROOT / "simulacion_pose" / "checkpoints"
MANIFIESTOS = RAIZ / "experiments/preprocessing/homes" / "manifiestos"

K = 10
ALFAS = [
    1.0,
    100.0,
    0.5,
]  # Se comienza con α = 1 para comprobar primero la referencia FedAvg.
TASAS = [0.2, 0.4, 0.6, 0.8]
REPETICIONES = 5
RONDAS = 300
SOBREMUESTREO = 20
MU_FEDPROX = 0.01
PROB_CAER, PROB_VOLVER = 0.1, 0.3


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def nombre(c):
    base = f"pose_K{K}_a{c['alfa']:g}"
    if c["tipo"] == "caida":
        base += f"_pcaer{PROB_CAER:g}_pvolver{PROB_VOLVER:g}"
    else:
        base += f"_t{c['tasa']:g}_r{c['rep']}"
    return f"{base}_{c['algoritmo']}_sm{SOBREMUESTREO}_R{RONDAS}"


def excluidos(tasa, rep):
    """Devuelve los hogares sin video en el escenario seleccionado."""
    if tasa == 0:
        return []
    esc = pd.read_csv(MANIFIESTOS / "escenarios_modalidades_faltantes.csv")
    sel = esc[(esc.K == K) & (esc.tasa_incompletos == tasa) & (esc.repeticion == rep)]
    return sorted(int(h) for h in sel[sel.modalidad_faltante == "video"].hogar)


def plan(bloques):
    corridas = []
    if "heterogeneidad" in bloques:
        for alfa in ALFAS:
            for alg in ("fedavg", "fedprox"):
                corridas.append(
                    {"tipo": "base", "alfa": alfa, "algoritmo": alg, "tasa": 0.0, "rep": 0}
                )
    if "caida" in bloques:
        for alfa in (100.0, 1.0):
            corridas.append(
                {"tipo": "caida", "alfa": alfa, "algoritmo": "fedavg", "tasa": 0.0, "rep": 0}
            )
    if "incompletos" in bloques:
        for alfa in ALFAS:
            for tasa in TASAS:
                for rep in range(REPETICIONES):
                    corridas.append(
                        {
                            "tipo": "incompletos",
                            "alfa": alfa,
                            "algoritmo": "fedavg",
                            "tasa": tasa,
                            "rep": rep,
                        }
                    )
    for c in corridas:
        c["nombre"] = nombre(c)
        c["excluidos"] = excluidos(c["tasa"], c["rep"])
    return corridas


def manifiesto_con_alfa(man, alfa):
    """Manifiesto del maestro con la parte previa de train repartida según la partición de α."""
    m = man.copy()
    part = pd.read_csv(MANIFIESTOS / f"video_K{K}_alfa{alfa:g}.csv")
    hogar = dict(zip(part.archivo, part.hogar))
    previa = (m.split == "train") & (m.fuente == "previa")
    nuevo = m.loc[previa, "ruta_previa"].map(hogar)
    if nuevo.isna().any():
        raise RuntimeError(
            f"α={alfa:g}: {int(nuevo.isna().sum())} ventanas previas sin hogar en la partición"
        )
    m.loc[previa, "hogar"] = nuevo.astype(int).astype(str)
    return m


def sin_hogares(man, fuera):
    if not fuera:
        return man
    fuera = {str(h) for h in fuera}
    return man[~((man.split == "train") & man.hogar.astype(str).isin(fuera))].reset_index(drop=True)


@torch.no_grad()
def logits(modelo, X, disp):
    modelo.eval()
    return np.concatenate(
        [
            modelo(x.to(disp)).squeeze(1).cpu().numpy()
            for (x,) in DataLoader(TensorDataset(X), batch_size=2048)
        ]
    )


def umbral_optimo_ba(p_val, y_val):
    """Selecciona el primer umbral de máxima balanced accuracy en la rejilla de validación."""
    candidatos = np.linspace(0.05, 0.95, 181)
    bas = [balanced_accuracy_score(y_val, (p_val > u).astype(int)) for u in candidatos]
    return float(candidatos[int(np.argmax(bas))])


def patron_markov(hogares, rondas, rng):
    """Genera caídas y retornos por ronda; todos los hogares comienzan disponibles."""
    estado = {h: True for h in hogares}
    patron = {h: [] for h in hogares}
    for _ in range(rondas):
        for h in hogares:
            if estado[h]:
                if rng.random() < PROB_CAER:
                    estado[h] = False
            elif rng.random() < PROB_VOLVER:
                estado[h] = True
            patron[h].append(estado[h])
    return patron


def entrenar(c, X, man_base, disp):
    n = c["nombre"]
    man = sin_hogares(manifiesto_con_alfa(man_base, c["alfa"]), c["excluidos"])
    hogares, val, replicas = P4.datasets(X, man, SOBREMUESTREO)
    tam = {h: len(d) for h, d in hogares.items()}
    nombres_h = sorted(hogares)
    random.seed(E.SEMILLA)
    np.random.seed(E.SEMILLA)
    torch.manual_seed(E.SEMILLA)
    clientes = {h: F.ClienteHogar(h, hogares[h], "pose", disp) for h in nombres_h}
    modelo = E.PoseTCN().to(disp)
    cfg = {"epocas_locales": 1, "mu": MU_FEDPROX if c["algoritmo"] == "fedprox" else 0.0}
    patron = (
        patron_markov(nombres_h, RONDAS, random.Random(E.SEMILLA)) if c["tipo"] == "caida" else None
    )

    carpeta = LOCAL / n
    carpeta.mkdir(parents=True, exist_ok=True)
    estado_f = carpeta / "estado.pt"
    if estado_f.exists():
        e = torch.load(estado_f, weights_only=False)
        params, mejor, historial, inicio = e["params"], e["mejor"], e["historial"], e["ronda"] + 1
        random.setstate(e["rng_py"])
        np.random.set_state(e["rng_np"])
        torch.set_rng_state(e["rng_torch"])
        log(f"{n}: se reanuda desde la ronda {inicio}")
    else:
        params = modelos.obtener_parametros(modelo)
        m0 = P4.auc_val(modelo, val, disp)
        historial, mejor, inicio = (
            [{"ronda": 0, **m0}],
            {"ronda": 0, "criterio": m0["criterio"], "params": params},
            1,
        )
        log(
            f"{n}: hogares {nombres_h} (excluidos {c['excluidos']}) | ventanas train con espejo {tam} | "
            f"réplicas recolectadas {replicas}"
        )

    t0 = time.time()
    for ronda in range(inicio, RONDAS + 1):
        participan = [h for h in nombres_h if patron is None or patron[h][ronda - 1]]
        m = {"ronda": ronda, "hogares_participantes": len(participan)}
        if participan:
            res, perdidas = [], []
            for h in participan:
                p, k, met = clientes[h].fit(params, cfg)
                res.append((p, k))
                perdidas.append(met["loss"])
            params = aggregate(res)
            modelos.cargar_parametros(modelo, params)
            m["perdida_local_media"] = float(np.mean(perdidas))
        else:
            m["perdida_local_media"] = float("nan")
        m.update(P4.auc_val(modelo, val, disp))
        historial.append(m)
        if m["criterio"] > mejor["criterio"]:
            mejor = {"ronda": ronda, "criterio": m["criterio"], "params": params}
        P4.guardar_atomico(
            {
                "params": params,
                "mejor": mejor,
                "historial": historial,
                "ronda": ronda,
                "rng_py": random.getstate(),
                "rng_np": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
            },
            estado_f,
        )
        if ronda % 50 == 0 or ronda == RONDAS:
            log(
                f"{n} ronda {ronda:>3}/{RONDAS}  criterio {m['criterio']:.3f}  "
                f"pérdida {m['perdida_local_media']:.3f}  ({time.time() - t0:.0f}s)"
            )

    modelos.cargar_parametros(modelo, mejor["params"])
    CORRIDAS.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), CORRIDAS / f"{n}.pt")
    resumen = {k: v for k, v in c.items()}
    resumen.update(
        {
            "protocolo": "experiments/baseline/pose (pose_*_sm20_R300)",
            "K": K,
            "rondas": RONDAS,
            "sobremuestreo_pct": SOBREMUESTREO,
            "replicas_recolectadas": replicas,
            "mu": cfg["mu"],
            "semilla": E.SEMILLA,
            "hogares": nombres_h,
            "ejemplos_train_por_hogar": tam,
            "ronda_elegida": mejor["ronda"],
            "criterio_elegido": mejor["criterio"],
            "historial": historial,
        }
    )
    if patron is not None:
        resumen.update(
            {
                "prob_caer": PROB_CAER,
                "prob_volver": PROB_VOLVER,
                "fraccion_rondas_caido_por_hogar": {
                    h: 1 - sum(v) / RONDAS for h, v in patron.items()
                },
                "rondas_sin_participantes": sum(
                    1 for r in range(RONDAS) if not any(patron[h][r] for h in nombres_h)
                ),
            }
        )
    return modelo, resumen


def evaluar(n, modelo, X, ev, disp):
    """Temperatura y umbral elegidos en val por fuente; métricas en test con 0.5 y con el umbral calibrado."""
    L = logits(modelo, X, disp)[ev.fila.to_numpy()]
    y = ev.etiqueta.to_numpy()
    filas, guardar = [], {}
    for fuente in ("previa", "recolectada"):
        v = ((ev.split == "val") & (ev.fuente == fuente)).to_numpy()
        t = ((ev.split == "test") & (ev.fuente == fuente)).to_numpy()
        T = FU.fit_temperature(L[v], y[v])
        p = FU.sigmoid(L / T)
        u = umbral_optimo_ba(p[v], y[v])
        for tipo, umbral, pt in (("0.5", 0.5, p[t]), ("calibrado", u, p[t] - u + 0.5)):
            r = metricas_extendidas(pt, y[t], nombre=f"{n}_{fuente}_{tipo}")
            r.pop("matriz_confusion", None)
            filas.append(
                {
                    "corrida": n,
                    "fuente": fuente,
                    "tipo_umbral": tipo,
                    "umbral": round(umbral, 3),
                    "temperatura": float(T),
                    **r,
                }
            )
        guardar[f"logits_val_{fuente}"], guardar[f"y_val_{fuente}"] = L[v], y[v]
        guardar[f"logits_test_{fuente}"], guardar[f"y_test_{fuente}"] = L[t], y[t]
    np.savez(CORRIDAS / f"{n}_logits.npz", **guardar)
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bloques",
        nargs="+",
        default=["heterogeneidad", "caida", "incompletos"],
        choices=["heterogeneidad", "caida", "incompletos"],
    )
    ap.add_argument("--solo_plan", action="store_true", help="muestra el plan sin entrenar")
    ap.add_argument(
        "--prueba",
        type=Path,
        default=None,
        help="prueba de humo: 2 rondas, solo la primera corrida, todo en esta carpeta (no en salida/)",
    )
    a = ap.parse_args()
    global RONDAS, SALIDA, CORRIDAS, METRICAS, LOCAL
    if a.prueba:
        RONDAS, SALIDA = 2, a.prueba
        CORRIDAS, METRICAS, LOCAL = SALIDA / "corridas", SALIDA / "metricas", SALIDA / "checkpoints"
    corridas = plan(a.bloques)
    reales = [c for c in corridas if c["tipo"] != "incompletos" or c["excluidos"]]
    if a.prueba:
        reales = [next(c for c in reales if c["tipo"] == "caida")]
    log(
        f"Plan: {len(corridas)} escenarios, {len(reales)} corridas a entrenar "
        f"({len(corridas) - len(reales)} escenarios incompletos sin hogares sin video = corrida completa del mismo α)"
    )
    (SALIDA).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{k: (str(v) if k == "excluidos" else v) for k, v in c.items()} for c in corridas]
    ).to_csv(SALIDA / "plan_corridas.csv", index=False)
    if a.solo_plan:
        return
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, man = P4.cargar()
    ev = man[man.split.isin(["val", "test"])].reset_index(drop=True)
    log(f"Dispositivo {disp} | características {tuple(X.shape)}")
    METRICAS.mkdir(parents=True, exist_ok=True)
    fallidas = []
    for c in reales:
        n = c["nombre"]
        if (METRICAS / f"{n}.csv").exists():
            log(f"{n}: ya terminada, se salta")
            continue
        try:
            modelo, resumen = entrenar(c, X, man, disp)
            met = evaluar(n, modelo, X, ev, disp)
            (CORRIDAS / f"{n}.json").write_text(
                json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
            )
            met.to_csv(METRICAS / f"{n}.csv", index=False)
            r = met[(met.fuente == "recolectada")].set_index("tipo_umbral")
            log(
                f"{n}: TERMINADA. Ronda {resumen['ronda_elegida']} | recolectada AUC {r.loc['0.5', 'auc']:.3f} "
                f"BA 0.5 {r.loc['0.5', 'ba']:.3f} -> calibrado {r.loc['calibrado', 'ba']:.3f}"
            )
        except Exception:
            log(f"{n}: FALLÓ\n{traceback.format_exc()}")
            fallidas.append(n)
    if fallidas:
        sys.exit(f"Corridas con error: {fallidas}")
    log("Todas las corridas terminadas.")


if __name__ == "__main__":
    main()
