"""Ajusta los clasificadores audiovisuales con los datos recolectados de cada hogar."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/multimodal/previous"
RAIZ = ROOT
FEDERADO = RAIZ / "experiments/federated/audio_fisio"
import movifed.federated.federado as F  # noqa: E402
from movifed.federated.modelos import cargar_parametros, crear_modelo, obtener_parametros  # noqa: E402

DATOS = RAIZ / "experiments/preprocessing/collected" / "salida"
CLIPS = Path(os.environ.get("MOVIFED_RECOLECCION_LOCAL", CACHE_ROOT / "recoleccion")) / "clips_224"
SALIDA, LOGITS = AQUI / "ajuste", AQUI / "logits"
BASE = "K10_a1_t0_r0_fedavg_R50"
LR_AJUSTE, MU, SEMILLA = 1e-4, 0.01, 20260926
NOMBRE_FED = {"video": "video", "audio": "audio_xdv"}


class ClipsRecoleccion(Dataset):
    """Carga clips recolectados y aplica la normalización y el aumento de video."""

    def __init__(self, claves, etiquetas, entrenamiento=False):
        self.claves, self.etiquetas, self.entrenamiento = (
            list(claves),
            list(etiquetas),
            entrenamiento,
        )

    def __len__(self):
        return len(self.claves)

    def __getitem__(self, i):
        clip = (
            torch.load(CLIPS / f"{self.claves[i]}.pt", weights_only=True)
            .permute(3, 0, 1, 2)
            .float()
            / 127.5
            - 1.0
        )
        if self.entrenamiento:
            if random.random() < 0.5:
                clip = torch.flip(clip, dims=[-1])
            if random.random() < 0.5:
                clip = torch.clamp(clip * (1.0 + (random.random() - 0.5) * 0.3), -1.0, 1.0)
        return clip, torch.tensor(float(self.etiquetas[i]))


def datasets(modalidad, vf, emb):
    """({hogar: Dataset train}, Dataset val). Sin clips repetidos dentro de un hogar ni en val."""
    tr = vf[vf.split == "train"]
    va = vf[vf.split == "val"].drop_duplicates("clip_key")
    if modalidad == "video":
        hog = {
            h: ClipsRecoleccion(g.clip_key, g.etiqueta, True)
            for h, g in tr.drop_duplicates(["hogar", "clip_key"]).groupby("hogar")
        }
        return hog, ClipsRecoleccion(va.clip_key, va.etiqueta)
    hog = {
        h: TensorDataset(
            emb[g.idx_audio.to_numpy()], torch.tensor(g.etiqueta.to_numpy(), dtype=torch.float32)
        )
        for h, g in tr.drop_duplicates(["hogar", "clip_key"]).groupby("hogar")
    }
    return hog, TensorDataset(
        emb[va.idx_audio.to_numpy()], torch.tensor(va.etiqueta.to_numpy(), dtype=torch.float32)
    )


@torch.no_grad()
def logits_todas(modelo, modalidad, ventanas, emb, disp):
    modelo.eval()
    if modalidad == "audio":
        return modelo(emb.to(disp)).squeeze(1).cpu().numpy()
    ds = ClipsRecoleccion(ventanas.clip_key, np.zeros(len(ventanas)))
    return np.concatenate(
        [modelo(x.to(disp)).squeeze(1).cpu().numpy() for x, _ in DataLoader(ds, batch_size=16)]
    )


def correr(modalidad, algoritmo, rondas, vf, ventanas, emb, disp, sufijo=""):
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    mod_f = NOMBRE_FED[modalidad]
    F.LR[mod_f] = LR_AJUSTE
    hogares, val = datasets(modalidad, vf, emb)
    tam = {int(h): len(d) for h, d in hogares.items()}
    if algoritmo == "centralizado":
        hogares = {0: ConcatDataset(list(hogares.values()))}
    clientes = [F.ClienteHogar(h, d, mod_f, disp) for h, d in hogares.items()]
    modelo = crear_modelo(mod_f).to(disp)
    modelo.load_state_dict(
        torch.load(
            FEDERADO / "resultados" / f"{mod_f}_{BASE}_modelo_global.pt",
            map_location=disp,
            weights_only=True,
        )
    )
    params = obtener_parametros(modelo)
    cfg = {"epocas_locales": 1, "mu": MU if algoritmo == "fedprox" else 0.0}

    met, _, _ = F.evaluar(modelo, val, disp, F.LOTE[mod_f])
    historial = [{"ronda": 0, **met}]
    mejor = (met["auc_roc"], 0, params)
    print(
        f"[{modalidad} {algoritmo}] ejemplos train por hogar: {tam} | val: {len(val)} | "
        f"ronda 0: AUC val {met['auc_roc']:.3f}",
        flush=True,
    )
    t0 = time.time()
    for ronda in range(1, rondas + 1):
        res, perdidas = [], []
        for c in clientes:
            p, n, m = c.fit(params, cfg)
            res.append((p, n))
            perdidas.append(m["loss"])
        params = aggregate(res)
        cargar_parametros(modelo, params)
        met, _, _ = F.evaluar(modelo, val, disp, F.LOTE[mod_f])
        historial.append(
            {
                "ronda": ronda,
                "perdida_local_media": float(np.mean(perdidas)),
                "segundos": time.time() - t0,
                **met,
            }
        )
        if met["auc_roc"] > mejor[0]:
            mejor = (met["auc_roc"], ronda, params)
        print(
            f"  ronda {ronda:>2}/{rondas}  AUC val {met['auc_roc']:.3f}  BA val {met['balanced_accuracy']:.3f}  "
            f"pérdida {np.mean(perdidas):.3f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )

    cargar_parametros(modelo, mejor[2])
    nombre = f"{modalidad}_{algoritmo}{sufijo}"
    torch.save(modelo.state_dict(), SALIDA / f"{nombre}_modelo.pt")
    np.save(SALIDA / f"{nombre}_logits.npy", logits_todas(modelo, modalidad, ventanas, emb, disp))
    (SALIDA / f"{nombre}.json").write_text(
        json.dumps(
            {
                "modalidad": modalidad,
                "algoritmo": algoritmo,
                "partida": BASE,
                "lr": LR_AJUSTE,
                "rondas": rondas,
                "mu": cfg["mu"],
                "ronda_elegida": mejor[1],
                "auc_val_elegida": mejor[0],
                "ejemplos_por_hogar": tam,
                "historial": historial,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"  -> ronda elegida por val: {mejor[1]} (AUC val {mejor[0]:.3f}), {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


def ensamblar(sufijo=""):
    """ajuste/logits/ajuste_<algoritmo><sufijo>.npz cuando ya están video y audio de ese algoritmo.
    Si una modalidad no tiene corrida con ese sufijo (p. ej. video en _R100), se usa la de 30 rondas.
    Va en ajuste/ (no en logits/) para no mezclar con el estado previo al ajuste."""
    fisio = np.load(LOGITS / "fedavg_a1.npz")["fisio"]
    (SALIDA / "logits").mkdir(exist_ok=True)

    def archivo(mod, alg):
        f = SALIDA / f"{mod}_{alg}{sufijo}_logits.npy"
        return f if f.exists() else SALIDA / f"{mod}_{alg}_logits.npy"

    for alg in ("fedavg", "fedprox", "centralizado"):
        v, a = archivo("video", alg), archivo("audio", alg)
        if v.exists() and a.exists():
            np.savez(
                SALIDA / "logits" / f"ajuste_{alg}{sufijo}.npz",
                video=np.load(v),
                audio=np.load(a),
                fisio=fisio,
            )
            print(
                f"Ensamblado ajuste/logits/ajuste_{alg}{sufijo}.npz (video: {v.name}, audio: {a.name})"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modalidades", nargs="+", default=["audio", "video"])
    p.add_argument("--algoritmos", nargs="+", default=["fedavg", "centralizado", "fedprox"])
    p.add_argument("--rondas", type=int, default=30)
    p.add_argument(
        "--sufijo",
        default="",
        help="se agrega al nombre de las salidas (p. ej. _R100) para no pisar otras corridas",
    )
    a = p.parse_args()
    SALIDA.mkdir(exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vf = pd.read_csv(DATOS / "ventanas_fusion.csv")
    ventanas = pd.read_csv(DATOS / "ventanas_unicas.csv")
    emb = torch.as_tensor(np.load(DATOS / "audio_embeddings.npy"))
    for modalidad in a.modalidades:
        for algoritmo in a.algoritmos:
            if (SALIDA / f"{modalidad}_{algoritmo}{a.sufijo}.json").exists():
                print(f"[{modalidad} {algoritmo}{a.sufijo}] ya existe, se salta")
                continue
            correr(modalidad, algoritmo, a.rondas, vf, ventanas, emb, disp, a.sufijo)
    ensamblar(a.sufijo)


if __name__ == "__main__":
    main()
