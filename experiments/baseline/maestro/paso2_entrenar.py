"""Entrena referencias centralizadas y federadas con los datos del maestro.

Selecciona la ronda por la media del AUC de validación de ambas fuentes y conserva el estado
aleatorio al reanudar.
"""

import argparse
import ctypes
import json
import random
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

import movifed.simulation.maestro as M
import movifed.federated.federado as F  # noqa: E402
from movifed.federated.modelos import cargar_parametros, crear_modelo, obtener_parametros  # noqa: E402

CORRIDAS = ["audio_fedavg", "audio_centralizado", "video_fedavg", "video_centralizado"]
# _smPP replica las ventanas recolectadas para aproximar PP % del entrenamiento en cada hogar.
CORRIDAS_SM = [f"audio_{a}_sm{p}" for p in (20, 50) for a in ("fedavg", "centralizado")]
# FedProx conserva μ = 0.01 y las mismas variantes de sobremuestreo.
MU_FEDPROX = 0.01
CORRIDAS_FEDPROX = ["audio_fedprox", "audio_fedprox_sm20", "audio_fedprox_sm50"]
NOMBRE_FED = {"audio": "audio_xdv", "video": "video"}


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def no_suspender():
    try:  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, solo mientras viva el proceso
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def factor_sobremuestreo(tr, pct):
    """Réplicas de cada ventana recolectada para que pesen ~pct % del train (1 = sin sobremuestreo)."""
    if not pct:
        return 1
    n_prev, n_rec = (tr.fuente == "previa").sum(), (tr.fuente == "recolectada").sum()
    return max(1, round(pct / (100 - pct) * n_prev / n_rec))


def datasets(modalidad, pct=0):
    man = M.cargar_manifiesto(modalidad)
    tr, va = man[man.split == "train"], man[man.split == "val"]
    r = factor_sobremuestreo(tr, pct)
    if r > 1:
        tr = pd.concat(
            [tr[tr.fuente == "previa"]] + [tr[tr.fuente == "recolectada"]] * r, ignore_index=True
        )
    if modalidad == "video":
        hog = {int(h): M.ClipsMaestro(g, entrenamiento=True) for h, g in tr.groupby("hogar")}
        val = {f: M.ClipsMaestro(g) for f, g in va.groupby("fuente")}
    else:
        hog = {int(h): TensorDataset(*M.tensores_audio(g)) for h, g in tr.groupby("hogar")}
        val = {f: TensorDataset(*M.tensores_audio(g)) for f, g in va.groupby("fuente")}
    return hog, val, r


@torch.no_grad()
def auc_val(modelo, val, disp, modalidad):
    modelo.eval()
    res = {}
    for fuente, ds in val.items():
        lote = 1024 if modalidad == "audio" else 32
        p, y = [], []
        for x, t in DataLoader(ds, batch_size=lote):
            p.append(torch.sigmoid(modelo(x.to(disp))).squeeze(1).cpu())
            y.append(t)
        res[f"auc_val_{fuente}"] = float(roc_auc_score(torch.cat(y).numpy(), torch.cat(p).numpy()))
    res["criterio"] = float(np.mean([res["auc_val_previa"], res["auc_val_recolectada"]]))
    return res


def guardar_atomico(obj, ruta):
    tmp = ruta.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(ruta)


def correr(nombre, disp):
    partes = nombre.split("_")
    modalidad, algoritmo = partes[0], partes[1]
    pct = int(partes[2][2:]) if len(partes) > 2 else 0
    mod_f = NOMBRE_FED[modalidad]
    carpeta = M.LOCAL / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    estado_f = carpeta / "estado.pt"

    hogares, val, replicas = datasets(modalidad, pct)
    if replicas > 1:
        log(
            f"{nombre}: cada ventana recolectada se replica {replicas} veces (objetivo ~{pct} % del train)"
        )
    tam = {h: len(d) for h, d in hogares.items()}
    if algoritmo == "centralizado":
        hogares = {0: ConcatDataset(list(hogares.values()))}
    random.seed(M.SEMILLA)
    np.random.seed(M.SEMILLA)
    torch.manual_seed(M.SEMILLA)
    clientes = [F.ClienteHogar(h, d, mod_f, disp) for h, d in hogares.items()]
    modelo = crear_modelo(mod_f).to(disp)
    cfg = {"epocas_locales": 1, "mu": MU_FEDPROX if algoritmo == "fedprox" else 0.0}

    if estado_f.exists():
        e = torch.load(estado_f, weights_only=False)
        params, mejor, historial, inicio = e["params"], e["mejor"], e["historial"], e["ronda"] + 1
        random.setstate(e["rng_py"])
        np.random.set_state(e["rng_np"])
        torch.set_rng_state(e["rng_torch"])
        if torch.cuda.is_available() and e.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(e["rng_cuda"])
        log(
            f"{nombre}: se reanuda desde la ronda {inicio} (mejor hasta ahora: ronda {mejor['ronda']}, "
            f"criterio {mejor['criterio']:.3f})"
        )
    else:
        params = obtener_parametros(modelo)
        cargar_parametros(modelo, params)
        m0 = auc_val(modelo, val, disp, modalidad)
        historial = [{"ronda": 0, **m0}]
        mejor = {"ronda": 0, "criterio": m0["criterio"], "params": params}
        inicio = 1
        log(
            f"{nombre}: ejemplos de train por hogar {tam} | val previa {len(val['previa'])}, "
            f"recolectada {len(val['recolectada'])} | ronda 0: criterio {m0['criterio']:.3f}"
        )

    t0 = time.time()
    for ronda in range(inicio, M.RONDAS + 1):
        res, perdidas = [], []
        for c in clientes:
            p, n, met = c.fit(params, cfg)
            res.append((p, n))
            perdidas.append(met["loss"])
        params = aggregate(res)
        cargar_parametros(modelo, params)
        m = auc_val(modelo, val, disp, modalidad)
        historial.append({"ronda": ronda, "perdida_local_media": float(np.mean(perdidas)), **m})
        if m["criterio"] > mejor["criterio"]:
            mejor = {"ronda": ronda, "criterio": m["criterio"], "params": params}
        guardar_atomico(
            {
                "params": params,
                "mejor": mejor,
                "historial": historial,
                "ronda": ronda,
                "rng_py": random.getstate(),
                "rng_np": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            estado_f,
        )
        hechas = ronda - inicio + 1
        resta = (time.time() - t0) / hechas * (M.RONDAS - ronda)
        log(
            f"{nombre} ronda {ronda:>2}/{M.RONDAS}  AUC val previa {m['auc_val_previa']:.3f}  "
            f"recolectada {m['auc_val_recolectada']:.3f}  pérdida {np.mean(perdidas):.3f}  quedan ~{resta / 60:.0f} min"
        )

    cargar_parametros(modelo, mejor["params"])
    (M.SALIDA / "modelos").mkdir(exist_ok=True)
    torch.save(modelo.state_dict(), M.SALIDA / "modelos" / f"{nombre}.pt")
    (M.SALIDA / "modelos" / f"{nombre}.json").write_text(
        json.dumps(
            {
                "corrida": nombre,
                "desde_cero": True,
                "mu": cfg["mu"],
                "sobremuestreo_pct": pct,
                "replicas_recolectadas": replicas,
                "rondas": M.RONDAS,
                "ronda_elegida": mejor["ronda"],
                "criterio_elegido": mejor["criterio"],
                "lr": F.LR[mod_f],
                "lote": F.LOTE[mod_f],
                "ejemplos_train_por_hogar": tam,
                "historial": historial,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log(
        f"{nombre}: TERMINADA. Ronda elegida por val: {mejor['ronda']} (criterio {mejor['criterio']:.3f})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corridas", nargs="+", default=CORRIDAS, choices=CORRIDAS + CORRIDAS_SM + CORRIDAS_FEDPROX
    )
    a = ap.parse_args()
    no_suspender()
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Dispositivo: {disp} ({torch.cuda.get_device_name(0) if disp.type == 'cuda' else 'CPU'})")
    fallidas = []
    for nombre in a.corridas:
        if (M.SALIDA / "modelos" / f"{nombre}.json").exists():
            log(f"{nombre}: ya terminada, se salta")
            continue
        try:
            correr(nombre, disp)
        except Exception:
            log(f"{nombre}: FALLÓ\n{traceback.format_exc()}")
            fallidas.append(nombre)
    if fallidas:
        log(
            f"Corridas con error: {fallidas}. Relanzar el script continúa desde el último checkpoint."
        )
        sys.exit(1)
    log("Todas las corridas terminadas.")


if __name__ == "__main__":
    main()
