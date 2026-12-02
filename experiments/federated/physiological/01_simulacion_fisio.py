"""Simula las variantes fisiológicas 3A/4A, hogares incompletos y desconexiones.

Este protocolo reserva actores para validación. La cadena final reutiliza su entrenamiento con
la separación descrita en PROTOCOL.md.
"""

import argparse
import importlib.util
import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from movifed.paths import ROOT

AQUI = ROOT / "experiments/federated/physiological"
RAIZ = ROOT
_spec = importlib.util.spec_from_file_location(
    "v27", ROOT / "experiments/baseline/physiological_3a/01_variantes_fisio.py"
)
M1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(
    M1
)  # Etiquetas A, variantes de entradas y motor fisiológico de referencia.
FED, D = M1.FED, M1.D
from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402

SALIDA = AQUI / "salida"
RES6 = RAIZ / "experiments/federated/audio_fisio" / "resultados"
ACTORES_VAL = [15, 17, 20]
SEMILLA, RONDAS, MU = 20260926, 50, 0.01
PROB_CAER, PROB_VOLVER = 0.1, 0.3


def plan():
    c = [
        dict(
            nombre6="fisio_K10_a100_t0_r0_centralizado_R50",
            K=10,
            algoritmo="centralizado",
            tasa=0.0,
            rep=0,
        ),
        dict(nombre6="fisio_K10_a1_t0_r0_fedavg_R50", K=10, algoritmo="fedavg", tasa=0.0, rep=0),
        dict(
            nombre6="fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
            K=10,
            algoritmo="fedprox",
            tasa=0.0,
            rep=0,
        ),
        dict(nombre6="fisio_K3_a1_t0_r0_fedavg_R50", K=3, algoritmo="fedavg", tasa=0.0, rep=0),
        dict(nombre6="fisio_K5_a1_t0_r0_fedavg_R50", K=5, algoritmo="fedavg", tasa=0.0, rep=0),
    ]
    for tasa in (0.2, 0.4, 0.6, 0.8):
        for rep in range(5):
            c.append(
                dict(
                    nombre6=f"fisio_K10_a1_t{tasa:g}_r{rep}_fedavg_R50",
                    K=10,
                    algoritmo="fedavg",
                    tasa=tasa,
                    rep=rep,
                )
            )
    for x in c:
        x["tipo"] = "simulacion_6"
    c.append(
        dict(
            nombre6="fisio_K10_a1_pcaer0.1_pvolver0.3_fedavg_R50_s20260926 (16.)",
            K=10,
            algoritmo="fedavg",
            tasa=0.0,
            rep=0,
            tipo="caida_16",
        )
    )
    return c


def excluidos(K, tasa, rep):
    esc = pd.read_csv(D.MANIFIESTOS / "escenarios_modalidades_faltantes.csv")
    sel = esc[(esc.K == K) & (esc.tasa_incompletos == tasa) & (esc.repeticion == rep)]
    return set(sel[sel.modalidad_faltante == "fisio"].hogar)


def patron_markov(hogares, rng):
    """Genera la disponibilidad de los hogares por ronda con las probabilidades de caída y retorno."""
    estado = {h: True for h in hogares}
    patron = {h: [] for h in hogares}
    for _ in range(RONDAS):
        for h in hogares:
            if estado[h]:
                if rng.random() < PROB_CAER:
                    estado[h] = False
            elif rng.random() < PROB_VOLVER:
                estado[h] = True
            patron[h].append(estado[h])
    return patron


def entrenar(tabla, cols, etq, c, actores_val):
    """Construye hogares con la partición fisiológica de referencia y llama a entrenar_hogares."""
    fuera = excluidos(c["K"], c["tasa"], c["rep"])
    man = pd.read_csv(D.MANIFIESTOS / f"fisio_K{c['K']}.csv")
    man = man[~man.actor_id.isin(actores_val)]
    entrenamiento = tabla[
        tabla.actor_id.isin(man.actor_id)
    ]  # Las estadísticas se calculan sobre todos los hogares, antes de retirar modalidades.
    media, desvio = entrenamiento[cols].mean().values, entrenamiento[cols].std().values
    hog = {}
    for h, g in man.groupby("hogar"):
        if h in fuera:
            continue
        t = tabla[tabla.actor_id.isin(g.actor_id)]
        if len(t):
            hog[h] = D.TablaFisio(t[cols].values, t[etq].values)
    test_t = tabla[tabla.actor_id.isin(M1.ACT_TEST)]
    test = D.TablaFisio(test_t[cols].values, test_t[etq].values)
    val = None
    if actores_val:
        v = tabla[tabla.actor_id.isin(actores_val)]
        val = D.TablaFisio(v[cols].values, v[etq].values)
    p_val, y_val, p_test, y_test, modelo, info = entrenar_hogares(
        hog, test, val, media, desvio, c["algoritmo"], c["tipo"] == "caida_16"
    )
    info["hogares_sin_fisio"] = json.dumps(sorted(int(h) for h in fuera))
    return p_val, y_val, p_test, y_test, modelo, info


def entrenar_hogares(hog, test, val, media, desvio, algoritmo, caida=False):
    """Entrena hogares ya particionados con el motor fisiológico y las caídas configuradas."""
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    rng = random.Random(SEMILLA)
    disp = torch.device("cpu")
    c = {"algoritmo": algoritmo}
    tam = {int(h): len(ds) for h, ds in hog.items()}
    if c["algoritmo"] == "centralizado":
        hog = {0: ConcatDataset(list(hog.values()))}
    nombres = sorted(hog)
    patron = patron_markov(nombres, rng) if caida else None
    clientes = {h: FED.ClienteHogar(h, hog[h], "fisio", disp, media, desvio) for h in nombres}
    modelo = FED.crear_modelo("fisio", media, desvio).to(disp)
    params = FED.obtener_parametros(modelo)
    cfg = {"epocas_locales": 1, "mu": MU if c["algoritmo"] == "fedprox" else 0.0}
    sin_participantes = 0
    for ronda in range(RONDAS):
        participan = [h for h in nombres if patron is None or patron[h][ronda]]
        if participan:
            params = FED.aggregate([clientes[h].fit(params, cfg)[:2] for h in participan])
            FED.cargar_parametros(modelo, params)
        else:
            sin_participantes += 1
        _, p_test, y_test = FED.evaluar(
            modelo, test, disp, FED.LOTE["fisio"]
        )  # Se conserva la evaluación en cada ronda.
    p_val = y_val = None
    if val is not None:
        _, p_val, y_val = FED.evaluar(modelo, val, disp, FED.LOTE["fisio"])
    info = dict(hogares_que_entrenan=len(tam), filas_por_hogar=json.dumps(tam))
    if patron is not None:
        info.update(
            rondas_sin_participantes=sin_participantes,
            fraccion_rondas_caido=json.dumps(
                {int(h): round(1 - sum(v) / RONDAS, 2) for h, v in patron.items()}
            ),
        )
    return p_val, y_val, p_test, y_test, modelo, info


def tablas():
    "Las mismas tablas que experiments/baseline/physiological_3a/02_validacion_actores.py."
    d = pd.read_csv(M1.FISIO / "dataset_etiquetado_v2.csv")
    f = pd.read_csv(M1.FISIO / "features_fisio.csv")
    lab, _ = M1.etiquetas(d)
    d = pd.concat([d, lab], axis=1)
    base = d[d[M1.F11].notna().all(axis=1)].reset_index(drop=True)
    base["y_orig"] = f.riesgo_bin_true.values.astype(float)
    base["sin_scr"] = 0.0
    sin = d[d.eda_n_scr == 0].copy()
    sin["eda_scr_latency"] = (sin.end_sec_signal - sin.start_sec_signal) + M1.VENTANA_EXTRA_S
    sin = sin[sin[M1.F7].notna().all(axis=1)]
    sin["sin_scr"] = 1.0
    con_sin = pd.concat([base, sin], ignore_index=True)
    return {
        "1_original_referencia": (base, M1.F11, "y_orig"),
        "3A_sin_4_de_la_etiqueta": (base, M1.F7, "y_A"),
        "4A_con_frases_sin_scr": (con_sin, M1.F7 + ["sin_scr"], "y_A"),
    }


def verificar(var):
    """Comprueba las probabilidades de referencia usando la etiqueta original y sin separar
    validación.
    """
    base, cols, etq = var["1_original_referencia"]
    filas = []
    for c in plan():
        if c["tipo"] != "simulacion_6":
            continue
        _, _, p, y, _, _ = entrenar(base, cols, etq, c, [])
        o = np.load(RES6 / f"{c['nombre6']}_probs_test.npz")
        filas.append(
            dict(
                corrida=c["nombre6"],
                max_dif_prob=float(np.abs(p - o["probs"]).max()),
                etiquetas_iguales=bool((y == o["labels"]).all()),
            )
        )
        print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "verificacion_6.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar", action="store_true")
    a = ap.parse_args()
    for sub in ("probs", "modelos"):
        (SALIDA / sub).mkdir(parents=True, exist_ok=True)
    var = tablas()
    if a.verificar:
        verificar(var)
        return
    filas, corridas = [], []
    for nombre, (tabla, cols, etq) in var.items():
        for c in plan():
            corr = f"{nombre}__{c['nombre6'].split(' ')[0]}"
            p_val, y_val, p_test, y_test, modelo, info = entrenar(tabla, cols, etq, c, ACTORES_VAL)
            np.savez(
                SALIDA / "probs" / f"{corr}.npz",
                p_val=p_val,
                y_val=y_val,
                p_test=p_test,
                y_test=y_test,
            )
            torch.save(modelo.state_dict(), SALIDA / "modelos" / f"{corr}.pt")
            u = umbral_optimo_ba(p_val, y_val)
            extra = dict(
                variante=nombre,
                corrida=corr,
                tipo=c["tipo"],
                corrida_original=c["nombre6"],
                K=c["K"],
                algoritmo=c["algoritmo"],
                tasa=c["tasa"],
                rep=c["rep"],
                entradas=len(cols),
            )
            filas.append(M1.fila(p_test, y_test, 0.5, conjunto="test", tipo_umbral="0.5", **extra))
            filas.append(
                M1.fila(
                    p_test,
                    y_test,
                    u,
                    conjunto="test",
                    tipo_umbral="oficial (max BA en val)",
                    **extra,
                )
            )
            filas.append(
                M1.fila(
                    p_val,
                    y_val,
                    u,
                    conjunto="validacion",
                    tipo_umbral="oficial (max BA en val)",
                    **extra,
                )
            )
            corridas.append({**extra, "umbral_oficial": u, **info})
            r0, r1 = filas[-3], filas[-2]
            print(
                f"{corr:<75} u={u:.3f} AUC {r0['auc']:.3f} BA {r0['ba']:.3f}->{r1['ba']:.3f}",
                flush=True,
            )
    pd.DataFrame(filas).to_csv(SALIDA / "metricas.csv", index=False)
    pd.DataFrame(corridas).to_csv(SALIDA / "corridas.csv", index=False)


if __name__ == "__main__":
    main()
