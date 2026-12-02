"""Compara metamodelos evidenciales centralizados, locales, FedAvg y FedProx."""

import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from flwr.common import ndarrays_to_parameters

import experiments.second_case.comun as CM

T0 = time.time()


def log(msg):
    print(f"[{datetime.now():%H:%M:%S} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def resumen_theta(meta):
    return {
        m: {
            "r": dict(zip(meta.clases[m], np.round(meta.r[m], 4).tolist())),
            "T": round(float(meta.T[m]), 4),
        }
        for m in meta.modalidades
    }


def hogares_del_pliegue(man, prueba, P):
    """{hogar: índices de ventanas} sin la participante de prueba (un hogar que queda vacío desaparece)."""
    out = {}
    for h, g in man[man.participante != prueba].groupby("hogar"):
        idx = np.where(np.isin(P, g.participante.values))[0]
        if len(idx):
            out[h] = idx
    return out


def federar(clientes, mods, rondas, iteraciones, mu, ponderacion, X, Y, te):
    meta_ref = CM.nuevo_meta(mods)
    theta = CM.theta_inicial(meta_ref)
    datos_te = {m: X[m][te] for m in mods}
    cfg = {"iteraciones_locales": iteraciones, "mu": mu}
    historial = []
    for ronda in range(1, rondas + 1):
        res = [c.fit([theta], cfg) for c in clientes]
        theta = CM.agregar(res, theta, meta_ref, ponderacion)
        n = np.array([r[1] for r in res], float)
        historial.append(
            {
                "ronda": ronda,
                "perdida_local": float(np.dot(n, [r[2]["loss"] for r in res]) / n.sum()),
                "perdida_prueba": CM.perdida_disponibles(
                    CM.fijar(meta_ref, theta), datos_te, Y[te]
                ),
            }
        )
    return CM.fijar(meta_ref, theta), historial


def correr(metodo, K, a, df, mods, X, Y, P):
    man = pd.read_csv(CM.MANIFIESTOS / f"hogares_K{K}.csv", dtype={"participante": str})
    pliegues = sorted(np.unique(P))[: a.pliegues] if a.pliegues else sorted(np.unique(P))
    preds, info = [], []
    bytes_actualizacion = sum(
        len(t) for t in ndarrays_to_parameters([CM.theta_inicial(CM.nuevo_meta(mods))]).tensors
    )
    for s in pliegues:
        t = time.time()
        te = np.where(P == s)[0]
        hog = hogares_del_pliegue(man, s, P)
        reg = {
            "participante_prueba": s,
            "hogares": {h: sorted(set(P[ix])) for h, ix in hog.items()},
        }
        if metodo == "centralizado":
            tr = np.concatenate(list(hog.values()))
            meta = CM.nuevo_meta(mods).entrenar({m: X[m][tr] for m in mods}, Y[tr], CM.C.GRUPOS)
            preds.append(
                CM.filas_prediccion(
                    CM.predecir_combinaciones(meta, X, mods, te),
                    Y,
                    P,
                    metodo=metodo,
                    K=K,
                    participante_prueba=s,
                    hogar_local="",
                )
            )
            reg.update(theta=resumen_theta(meta), iteraciones=meta.historial["iteraciones"])
        elif metodo == "local":
            reg["theta"] = {}
            for h, ix in hog.items():
                mods_h = [m for m in mods if np.isfinite(X[m][ix]).all(1).any()]
                meta = CM.nuevo_meta(mods).entrenar({m: X[m][ix] for m in mods}, Y[ix], CM.C.GRUPOS)
                sal = CM.predecir_combinaciones(meta, X, mods_h, te)
                if sal:
                    preds.append(
                        CM.filas_prediccion(
                            sal, Y, P, metodo=metodo, K=K, participante_prueba=s, hogar_local=h
                        )
                    )
                reg["theta"][h] = {"modalidades": mods_h, **resumen_theta(meta)}
        else:
            clientes = [CM.ClienteMetamodelo(h, ix, X, Y, mods) for h, ix in hog.items()]
            mu = a.mu if metodo == "fedprox" else 0.0
            pond = "ejemplos" if metodo == "fedavg_ejemplos" else "modalidad"
            meta, hist = federar(clientes, mods, a.rondas, a.iter_locales, mu, pond, X, Y, te)
            preds.append(
                CM.filas_prediccion(
                    CM.predecir_combinaciones(meta, X, mods, te),
                    Y,
                    P,
                    metodo=metodo,
                    K=K,
                    participante_prueba=s,
                    hogar_local="",
                )
            )
            reg.update(
                theta=resumen_theta(meta),
                historial=hist,
                ventanas_por_hogar={c.hogar: {"total": len(c.y), **c.n_mod} for c in clientes},
            )
        reg["segundos"] = round(time.time() - t, 2)
        info.append(reg)
        log(f"  {metodo} K={K} pliegue {s}: {len(hog)} hogares, {reg['segundos']:.1f} s")
    return pd.concat(preds, ignore_index=True), {
        "metodo": metodo,
        "K": K,
        "rondas": a.rondas,
        "iteraciones_locales": a.iter_locales,
        "mu": a.mu if metodo == "fedprox" else 0.0,
        "modalidades": mods,
        "parametros_theta": int(len(CM.theta_inicial(CM.nuevo_meta(mods)))),
        "bytes_por_actualizacion": int(bytes_actualizacion),
        "pliegues": info,
        "creado": datetime.now().isoformat(timespec="seconds"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[15, 5, 3])
    ap.add_argument(
        "--metodos",
        nargs="+",
        default=["centralizado", "local", "fedavg", "fedprox", "fedavg_ejemplos"],
    )
    ap.add_argument("--rondas", type=int, default=50)
    ap.add_argument(
        "--iter-locales", type=int, default=5, help="iteraciones de L-BFGS por hogar y ronda"
    )
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument(
        "--pliegues", type=int, default=0, help="0 = los 15; >0 = solo los primeros n (pruebas)"
    )
    ap.add_argument(
        "--prueba", action="store_true", help="humo: 2 pliegues, 3 rondas, salida en salida/prueba/"
    )
    a = ap.parse_args()
    if a.prueba:
        a.pliegues, a.rondas = 2, 3
        for nombre in ("CORRIDAS", "PREDICCIONES"):
            setattr(CM, nombre, CM.SALIDA / "prueba" / nombre.lower())
    CM.CORRIDAS.mkdir(parents=True, exist_ok=True)
    CM.PREDICCIONES.mkdir(parents=True, exist_ok=True)

    df, mods, X, Y, P = CM.cargar_datos()
    log(f"{len(df)} ventanas, {len(np.unique(P))} participantes, modalidades {mods}")
    plan = []
    for metodo in a.metodos:
        if metodo == "centralizado":
            plan.append((metodo, max(a.K), "centralizado"))
        elif metodo == "fedavg_ejemplos":
            if 15 in a.K:
                plan.append((metodo, 15, f"fedavg_ejemplos_K15_R{a.rondas}_E{a.iter_locales}"))
        elif metodo == "local":
            plan += [(metodo, K, f"local_K{K}") for K in a.K]
        else:
            sufijo = f"_mu{a.mu:g}" if metodo == "fedprox" else ""
            plan += [
                (metodo, K, f"{metodo}_K{K}_R{a.rondas}_E{a.iter_locales}{sufijo}") for K in a.K
            ]
    for metodo, K, nombre in plan:
        destino = CM.PREDICCIONES / f"{nombre}.csv"
        if destino.exists():
            log(f"{nombre}: ya existe, se salta")
            continue
        log(f"{nombre}: empieza")
        pred, info = correr(metodo, K, a, df, mods, X, Y, P)
        pred.to_csv(destino, index=False)
        (CM.CORRIDAS / f"{nombre}.json").write_text(
            json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        tot = pred[pred.combinacion == "+".join(mods)]
        if len(tot) and metodo != "local":
            f1 = CM.metricas(
                tot[[f"p{k}" for k in range(len(CM.GRUPOS))]].to_numpy(), tot.emocion.values
            )
            log(
                f"{nombre}: guardado · F1 macro {'+'.join(mods)} = {f1['F1_macro_5grupos']:.3f} (n = {f1['n']})"
            )
        else:
            log(f"{nombre}: guardado")
    log("Terminado.")


if __name__ == "__main__":
    main()
