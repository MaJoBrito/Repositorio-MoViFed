"""Entrena PoseTCN con FedAvg, FedProx y una referencia centralizada.

El aumento incluye ventanas espejadas. La validación selecciona la ronda y la variante de
sobremuestreo.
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
from torch.utils.data import ConcatDataset, TensorDataset

import movifed.modalities.video.esqueletos as E
import movifed.federated.federado as F  # noqa: E402
import movifed.federated.modelos as modelos  # noqa: E402

CORRIDAS = ["pose_fedavg", "pose_centralizado", "pose_fedavg_sm20", "pose_centralizado_sm20"]
CORRIDAS_FEDPROX = ["pose_fedprox", "pose_fedprox_sm20"]  # FedProx utiliza μ = 0.01.
MU_FEDPROX = 0.01
RONDAS = 50

# El registro de pose permite que ClienteHogar construya el clasificador con crear_modelo.
_crear_original = modelos.crear_modelo
F.crear_modelo = lambda modalidad, *a, **k: (
    E.PoseTCN() if modalidad == "pose" else _crear_original(modalidad, *a, **k)
)
F.LOTE["pose"], F.LR["pose"], F.WEIGHT_DECAY["pose"] = 32, 1e-3, 1e-4


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def cargar():
    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man = E.MA.cargar_manifiesto("video")
    man["fila"] = [fila[(f, c)] for f, c in zip(man.fuente, man.clave)]
    return X, man


def tensores(X, filas, espejo=False):
    x = X[torch.as_tensor(filas.fila.to_numpy())]
    y = torch.as_tensor(filas.etiqueta.to_numpy(), dtype=torch.float32)
    if espejo:
        x, y = torch.cat([x, E.espejar(x)]), torch.cat([y, y])
    return TensorDataset(x, y)


def datasets(X, man, pct):
    tr, va = man[man.split == "train"], man[man.split == "val"]
    r = 1
    if pct:
        n_prev, n_rec = (tr.fuente == "previa").sum(), (tr.fuente == "recolectada").sum()
        r = max(1, round(pct / (100 - pct) * n_prev / n_rec))
        tr = pd.concat(
            [tr[tr.fuente == "previa"]] + [tr[tr.fuente == "recolectada"]] * r, ignore_index=True
        )
    hog = {int(h): tensores(X, g, espejo=True) for h, g in tr.groupby("hogar")}
    val = {f: tensores(X, g) for f, g in va.groupby("fuente")}
    return hog, val, r


@torch.no_grad()
def auc_val(modelo, val, disp):
    modelo.eval()
    res = {}
    for fuente, ds in val.items():
        x, y = ds.tensors
        p = torch.sigmoid(modelo(x.to(disp))).squeeze(1).cpu().numpy()
        res[f"auc_val_{fuente}"] = float(roc_auc_score(y.numpy(), p))
    res["criterio"] = float(np.mean([res["auc_val_previa"], res["auc_val_recolectada"]]))
    return res


def guardar_atomico(obj, ruta):
    tmp = ruta.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(ruta)


def correr(base, X, man, disp, rondas=RONDAS, sufijo=""):
    nombre = base + sufijo
    partes = base.split("_")
    algoritmo, pct = partes[1], int(partes[2][2:]) if len(partes) > 2 else 0
    carpeta = E.LOCAL / "checkpoints" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    estado_f = carpeta / "estado.pt"
    hogares, val, replicas = datasets(X, man, pct)
    tam = {h: len(d) for h, d in hogares.items()}
    if algoritmo == "centralizado":
        hogares = {0: ConcatDataset(list(hogares.values()))}
    random.seed(E.SEMILLA)
    np.random.seed(E.SEMILLA)
    torch.manual_seed(E.SEMILLA)
    clientes = [F.ClienteHogar(h, d, "pose", disp) for h, d in hogares.items()]
    modelo = E.PoseTCN().to(disp)
    cfg = {"epocas_locales": 1, "mu": MU_FEDPROX if algoritmo == "fedprox" else 0.0}

    if estado_f.exists():
        e = torch.load(estado_f, weights_only=False)
        params, mejor, historial, inicio = e["params"], e["mejor"], e["historial"], e["ronda"] + 1
        random.setstate(e["rng_py"])
        np.random.set_state(e["rng_np"])
        torch.set_rng_state(e["rng_torch"])
        log(f"{nombre}: se reanuda desde la ronda {inicio}")
    else:
        params = modelos.obtener_parametros(modelo)
        m0 = auc_val(modelo, val, disp)
        historial, mejor, inicio = (
            [{"ronda": 0, **m0}],
            {"ronda": 0, "criterio": m0["criterio"], "params": params},
            1,
        )
        log(
            f"{nombre}: train por hogar (con espejo) {tam} | réplicas recolectadas {replicas} | ronda 0: {m0['criterio']:.3f}"
        )

    t0 = time.time()
    for ronda in range(inicio, rondas + 1):
        res, perdidas = [], []
        for c in clientes:
            p, n, met = c.fit(params, cfg)
            res.append((p, n))
            perdidas.append(met["loss"])
        params = aggregate(res)
        modelos.cargar_parametros(modelo, params)
        m = auc_val(modelo, val, disp)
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
            },
            estado_f,
        )
        if ronda % (5 if rondas <= 50 else 25) == 0 or ronda == rondas:
            log(
                f"{nombre} ronda {ronda:>2}/{rondas}  AUC val previa {m['auc_val_previa']:.3f}  "
                f"recolectada {m['auc_val_recolectada']:.3f}  pérdida {np.mean(perdidas):.3f}  ({time.time() - t0:.0f}s)"
            )

    modelos.cargar_parametros(modelo, mejor["params"])
    (E.SALIDA / "modelos").mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), E.SALIDA / "modelos" / f"{nombre}.pt")
    (E.SALIDA / "modelos" / f"{nombre}.json").write_text(
        json.dumps(
            {
                "corrida": nombre,
                "parametros": sum(p.numel() for p in modelo.parameters()),
                "caracteristicas": E.num_caracteristicas(),
                "mu": cfg["mu"],
                "sobremuestreo_pct": pct,
                "replicas_recolectadas": replicas,
                "espejo": True,
                "rondas": rondas,
                "ronda_elegida": mejor["ronda"],
                "criterio_elegido": mejor["criterio"],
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
    ap.add_argument("--corridas", nargs="+", default=CORRIDAS, choices=CORRIDAS + CORRIDAS_FEDPROX)
    ap.add_argument("--rondas", type=int, default=RONDAS)
    ap.add_argument(
        "--sufijo",
        default="",
        help="se agrega al nombre (p. ej. _R300) para no pisar otras corridas",
    )
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, man = cargar()
    log(
        f"Características {tuple(X.shape)} | PoseTCN: {sum(p.numel() for p in E.PoseTCN().parameters()):,} parámetros"
    )
    fallidas = []
    for base in a.corridas:
        nombre = base + a.sufijo
        if (E.SALIDA / "modelos" / f"{nombre}.json").exists():
            log(f"{nombre}: ya terminada, se salta")
            continue
        try:
            correr(base, X, man, disp, a.rondas, a.sufijo)
        except Exception:
            log(f"{nombre}: FALLÓ\n{traceback.format_exc()}")
            fallidas.append(nombre)
    if fallidas:
        sys.exit(f"Corridas con error: {fallidas}")
    log("Todas las corridas terminadas.")


if __name__ == "__main__":
    main()
