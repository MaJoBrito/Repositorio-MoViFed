"""Obtiene logits de los modelos globales sobre las ventanas recolectadas para calibración y
fusión.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/multimodal/previous"
RAIZ = ROOT
FEDERADO = RAIZ / "experiments/federated/audio_fisio"
from movifed.federated.modelos import crear_modelo  # noqa: E402
from movifed.federated.datos_hogares import FISIO_FEATURES, FISIO_FEATURES_CSV  # noqa: E402

RESULTADOS = FEDERADO / "resultados"
DATOS = RAIZ / "experiments/preprocessing/collected" / "salida"
CLIPS = Path(os.environ.get("MOVIFED_RECOLECCION_LOCAL", CACHE_ROOT / "recoleccion")) / "clips_224"
SALIDA = AQUI / "logits"

# Configuración -> (sufijo de video/audio, sufijo del fisiológico). Fisio no tiene α (se reparte por sujeto).
CONFIGS = {}
for alfa in ("100", "1", "0.5"):
    CONFIGS[f"fedavg_a{alfa}"] = (f"K10_a{alfa}_t0_r0_fedavg_R50", "K10_a1_t0_r0_fedavg_R50")
    CONFIGS[f"fedprox_a{alfa}"] = (
        f"K10_a{alfa}_t0_r0_fedprox_mu0.01_R50",
        "K10_a1_t0_r0_fedprox_mu0.01_R50",
    )
CONFIGS["centralizado"] = ("K10_a100_t0_r0_centralizado_R50", "K10_a100_t0_r0_centralizado_R50")


def cargar(modalidad, sufijo, disp):
    nombre = "audio_xdv" if modalidad == "audio" else modalidad
    carpeta = (
        RESULTADOS / "descontinuado" if modalidad == "video" else RESULTADOS
    )  # Video: descontinuado
    sd = torch.load(
        carpeta / f"{nombre}_{sufijo}_modelo_global.pt", map_location="cpu", weights_only=True
    )
    if modalidad == "fisio":  # Media/desvío viajan como buffers en el state_dict
        modelo = crear_modelo("fisio", np.zeros(len(FISIO_FEATURES)), np.ones(len(FISIO_FEATURES)))
    else:
        modelo = crear_modelo("audio_xdv" if modalidad == "audio" else "video")
    modelo.load_state_dict(sd)
    return modelo.to(disp).eval()


class Clips(Dataset):
    def __init__(self, claves):
        self.claves = claves

    def __len__(self):
        return len(self.claves)

    def __getitem__(self, i):
        clip = torch.load(CLIPS / f"{self.claves[i]}.pt", weights_only=True)
        return (
            clip.permute(3, 0, 1, 2).float() / 127.5 - 1.0
        )  # Misma normalización que el entrenamiento


@torch.no_grad()
def main():
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SALIDA.mkdir(exist_ok=True)
    ventanas = pd.read_csv(DATOS / "ventanas_unicas.csv")
    emb = torch.as_tensor(np.load(DATOS / "audio_embeddings.npy")).to(disp)
    fisio = torch.as_tensor(
        pd.read_csv(FISIO_FEATURES_CSV)[FISIO_FEATURES].values, dtype=torch.float32
    ).to(disp)
    print(
        f"{len(ventanas)} ventanas, {len(fisio)} filas fisiológicas, {len(CONFIGS)} configuraciones | {disp}"
    )

    t0 = time.time()
    videos = {c: cargar("video", s, disp) for c, (s, _) in CONFIGS.items()}
    logit_video = {c: [] for c in CONFIGS}
    loader = DataLoader(Clips(list(ventanas.clip_key)), batch_size=16, num_workers=0)
    for i, x in enumerate(loader):
        x = x.to(disp, non_blocking=True)
        for c, m in videos.items():
            logit_video[c].append(m(x).squeeze(1).cpu())
        if (i + 1) % 20 == 0:
            print(f"  video: {(i + 1) * 16}/{len(ventanas)}  {time.time() - t0:.0f}s", flush=True)
    print(f"Video listo en {time.time() - t0:.0f}s")

    for c, (s, s_fisio) in CONFIGS.items():
        np.savez(
            SALIDA / f"{c}.npz",
            video=torch.cat(logit_video[c]).numpy(),
            audio=cargar("audio", s, disp)(emb).squeeze(1).cpu().numpy(),
            fisio=cargar("fisio", s_fisio, disp)(fisio).squeeze(1).cpu().numpy(),
        )
    print(f"Guardado en {SALIDA} ({time.time() - t0:.0f}s en total)")


if __name__ == "__main__":
    main()
