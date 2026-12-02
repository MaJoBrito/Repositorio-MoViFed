"""Carga datos y ejecuta entrenamiento, calibración y evaluación de las referencias sin
recolectados.
"""

import json
import random
import time

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import TensorDataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/baseline/reference"
RAIZ = ROOT
import movifed.modalities.video.esqueletos as E  # noqa: E402
import experiments.baseline.pose.paso4_entrenar as P4  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402

F, modelos = P4.F, P4.modelos
SEMILLA, K, MU = 20260926, 10, 0.01
XD_LOCAL = CACHE_ROOT / "xdviolence" / "emparejado"
SALIDA = AQUI / "salida"
CKPT = CACHE_ROOT / "modelos_sin_recolectados"


def log(msg, archivo=None):
    linea = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(linea, flush=True)
    if archivo:
        with open(archivo, "a", encoding="utf-8") as f:
            f.write(linea + "\n")


def xd():
    ven = pd.read_csv(RAIZ / "experiments/preprocessing/xd_windows" / "salida" / "ventanas.csv")
    hog = pd.read_csv(SALIDA / "hogares_xd.csv").set_index("archivo").hogar
    ven["hogar"] = ven.archivo.map(hog)
    assert (
        ven[ven.split == "train"].hogar.notna().all()
        and ven[ven.split != "train"].hogar.isna().all()
    )
    return ven


def rwf():
    X = np.load(E.LOCAL / "caracteristicas.npy")
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man = pd.read_csv(
        RAIZ / "experiments/preprocessing/video_groups" / "salida" / "manifiesto_video.csv",
        keep_default_na=False,
    )
    assert (man.fuente == "previa").all()
    man["fila"] = [fila[(f, c)] for f, c in zip(man.fuente, man.clave)]
    part = pd.read_csv(
        RAIZ
        / "experiments/preprocessing/video_groups"
        / "salida"
        / "manifiestos"
        / "video_K10_alfa1.csv"
    )
    h = dict(zip(part.archivo, part.hogar))
    man["hogar"] = np.where(man.split == "train", man.ruta_previa.map(h), np.nan)
    assert man[man.split == "train"].hogar.notna().all()
    return X, man


class ClienteF16(F.ClienteHogar):
    """Mantiene los tensores de características en float16 y convierte cada lote a float32.

    Se conserva el orden de muestreo del motor de referencia.
    """

    def _lotes(self, lote):
        return ((x.float(), y) for x, y in super()._lotes(lote))


@torch.no_grad()
def logits(modelo, X, disp, lote=4096):
    modelo.eval()
    return np.concatenate(
        [
            modelo(X[i : i + lote].to(disp).float()).squeeze(1).cpu().numpy()
            for i in range(0, len(X), lote)
        ]
    )


def umbral_optimo_ba(p, y):
    c = np.linspace(0.05, 0.95, 181)
    return float(c[int(np.argmax([balanced_accuracy_score(y, (p > u).astype(int)) for u in c]))])


def entrenar(nombre, modalidad, hogares, val, algoritmo, rondas, disp, archivo_log):
    """hogares: {h: TensorDataset}; val: {fuente: (X, y)}. Devuelve (modelo con la mejor ronda, resumen)."""
    tam = {h: len(d) for h, d in hogares.items()}
    if algoritmo == "centralizado":
        hogares = {
            0: TensorDataset(
                torch.cat([d.tensors[0] for d in hogares.values()]),
                torch.cat([d.tensors[1] for d in hogares.values()]),
            )
        }
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    Cl = ClienteF16 if modalidad == "pose" else F.ClienteHogar
    clientes = [Cl(h, d, modalidad, disp) for h, d in sorted(hogares.items())]
    modelo = (E.PoseTCN() if modalidad == "pose" else modelos.crear_modelo(modalidad)).to(disp)
    cfg = {"epocas_locales": 1, "mu": MU if algoritmo == "fedprox" else 0.0}

    def criterio():
        r = {
            f"auc_val_{f}": float(roc_auc_score(y, logits(modelo, x, disp)))
            for f, (x, y) in val.items()
        }
        r["criterio"] = float(np.mean(list(r.values())))
        return r

    carpeta = CKPT / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    est = carpeta / "estado.pt"
    if est.exists():
        e = torch.load(est, weights_only=False)
        params, mejor, historial, inicio = e["params"], e["mejor"], e["historial"], e["ronda"] + 1
        random.setstate(e["rng_py"])
        np.random.set_state(e["rng_np"])
        torch.set_rng_state(e["rng_torch"])
        if torch.cuda.is_available() and e.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(e["rng_cuda"])
        log(f"{nombre}: se reanuda desde la ronda {inicio}", archivo_log)
    else:
        params = modelos.obtener_parametros(modelo)
        m0 = criterio()
        historial, mejor, inicio = (
            [{"ronda": 0, **m0}],
            {"ronda": 0, "criterio": m0["criterio"], "params": params},
            1,
        )
        log(f"{nombre}: ejemplos de train por hogar {tam} | ronda 0 {m0}", archivo_log)
    t0 = time.time()
    for ronda in range(inicio, rondas + 1):
        res, perd = [], []
        for c in clientes:
            p, n, met = c.fit(params, cfg)
            res.append((p, n))
            perd.append(met["loss"])
        params = aggregate(res)
        modelos.cargar_parametros(modelo, params)
        m = {"ronda": ronda, "perdida_local_media": float(np.mean(perd)), **criterio()}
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
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            est,
        )
        hechas = ronda - inicio + 1
        if ronda % (10 if rondas > 50 else 5) == 0 or ronda == rondas or ronda <= 2:
            log(
                f"{nombre} ronda {ronda:>3}/{rondas}  "
                + "  ".join(f"{k} {v:.3f}" for k, v in m.items() if k.startswith("auc"))
                + f"  pérdida {m['perdida_local_media']:.3f}  quedan ~{(time.time() - t0) / hechas * (rondas - ronda) / 60:.0f} min",
                archivo_log,
            )
    modelos.cargar_parametros(modelo, mejor["params"])
    resumen = {
        "corrida": nombre,
        "modalidad": modalidad,
        "algoritmo": algoritmo,
        "mu": cfg["mu"],
        "rondas": rondas,
        "K": K if algoritmo != "centralizado" else 1,
        "semilla": SEMILLA,
        "lote": F.LOTE[modalidad],
        "lr": F.LR[modalidad],
        "weight_decay": F.WEIGHT_DECAY[modalidad],
        "ejemplos_train_por_hogar": tam,
        "ronda_elegida": mejor["ronda"],
        "criterio_elegido": mejor["criterio"],
        "criterio": "media AUC val por fuente: " + ", ".join(val),
        "historial": historial,
    }
    return modelo, resumen


def evaluar(nombre, modelo, fuentes, disp, carpeta):
    """fuentes: {fuente: (X_val, y_val, X_test, y_test)} -> DataFrame de métricas; guarda logits."""
    filas, guardar = [], {}
    for f, (xv, yv, xt, yt) in fuentes.items():
        lv, lt = logits(modelo, xv, disp), logits(modelo, xt, disp)
        T = FU.fit_temperature(lv, yv)
        pv, pt = FU.sigmoid(lv / T), FU.sigmoid(lt / T)
        u = umbral_optimo_ba(pv, yv)
        for tipo, umbral, p in (("0.5", 0.5, pt), ("oficial", u, pt - u + 0.5)):
            r = metricas_extendidas(p, yt, nombre=f"{nombre}_{f}_{tipo}")
            r.pop("matriz_confusion", None)
            filas.append(
                {
                    "corrida": nombre,
                    "test": f,
                    "tipo_umbral": tipo,
                    "umbral": round(umbral, 3),
                    "temperatura": float(T),
                    **r,
                }
            )
        guardar.update(
            {f"logits_val_{f}": lv, f"y_val_{f}": yv, f"logits_test_{f}": lt, f"y_test_{f}": yt}
        )
    np.savez(carpeta / f"{nombre}_logits.npz", **guardar)
    return pd.DataFrame(filas)


def guardar_resumen(carpeta, nombre, modelo, resumen, met):
    torch.save(modelo.state_dict(), carpeta / f"{nombre}.pt")
    (carpeta / f"{nombre}.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    met.to_csv(carpeta / f"{nombre}_metricas.csv", index=False)
