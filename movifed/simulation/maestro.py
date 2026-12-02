"""Carga ventanas de las fuentes previas y recolectadas del dataset maestro.

Mantiene los manifiestos, el orden de los embeddings y la identidad de las cachés.
"""

import hashlib
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/baseline/maestro"
RAIZ = ROOT
from movifed.utils.rutas_compatibilidad import identidad_ruta

FEDERADO = RAIZ / "experiments/federated/audio_fisio"
os.environ.setdefault("MOVIFED_CACHE_VIDEO_LOCAL", str(CACHE_ROOT / "cache_video"))
import movifed.federated.datos_hogares as D  # noqa: E402

RECOLECCION = RAIZ / "experiments/preprocessing/collected" / "salida"
CLIPS_RECOLECCION = (
    Path(os.environ.get("MOVIFED_RECOLECCION_LOCAL", CACHE_ROOT / "recoleccion")) / "clips_224"
)
MANIFIESTOS_PREVIOS = RAIZ / "experiments/preprocessing/homes" / "manifiestos"
SALIDA = AQUI / "salida"  # Manifiestos y resultados (Drive)
LOCAL = CACHE_ROOT / "maestro"  # Checkpoints de entrenamiento
SEMILLA = 20260926
PROPORCION_RECOLECTADA = {"train": 0.5, "val": 0.3, "test": 0.2}
INTENTOS_SPLIT = 20000
K, ALFA = 10, 1
RONDAS = 50


def clave_previa(ruta, inicio):
    """Calcula MD5 de la identidad histórica de ruta e inicio de ventana."""
    return hashlib.md5(f"{identidad_ruta(ruta)}|{inicio}".encode()).hexdigest()


def ruta_clip(fuente, clave):
    if fuente == "recolectada":
        return CLIPS_RECOLECCION / f"{clave}.pt"
    return Path(os.environ["MOVIFED_CACHE_VIDEO_LOCAL"]) / f"{clave}.pt"


def cargar_manifiesto(modalidad):
    return pd.read_csv(SALIDA / f"manifiesto_{modalidad}.csv", keep_default_na=False)


class ClipsMaestro(Dataset):
    """Ventanas de video de ambas fuentes con normalización y aumento de entrenamiento."""

    def __init__(self, filas, entrenamiento=False):
        self.items = list(
            zip(filas.fuente, filas.clave, filas.ruta_previa, filas.inicio_previa, filas.etiqueta)
        )
        self.entrenamiento = entrenamiento

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fuente, clave, ruta, inicio, etiqueta = self.items[i]
        if fuente == "recolectada":
            clip = torch.load(CLIPS_RECOLECCION / f"{clave}.pt", weights_only=True)
        else:  # Se intenta la copia local y luego el almacenamiento externo, con reintentos.
            clip = D._clip(ruta, int(inicio))
        clip = clip.permute(3, 0, 1, 2).float() / 127.5 - 1.0
        if self.entrenamiento:
            if random.random() < 0.5:
                clip = torch.flip(clip, dims=[-1])
            if random.random() < 0.5:
                clip = torch.clamp(clip * (1.0 + (random.random() - 0.5) * 0.3), -1.0, 1.0)
        return clip, torch.tensor(float(etiqueta))


_EMB = {}


def embeddings_audio():
    """{fuente/parte: tensor [N, 1024]} con todas las ventanas de audio (en RAM, ~200 MB)."""
    if not _EMB:
        pool = torch.load(
            FEDERADO / "cache_audio_xdv" / "pool_cache.pt", map_location="cpu", weights_only=True
        )
        test = torch.load(
            FEDERADO / "cache_audio_xdv" / "test_cache.pt", map_location="cpu", weights_only=True
        )
        _EMB["previa_pool"], _EMB["previa_test"] = (
            pool["embeddings"].float(),
            test["embeddings"].float(),
        )
        _EMB["recolectada"] = torch.as_tensor(np.load(RECOLECCION / "audio_embeddings.npy")).float()
    return _EMB


def tensores_audio(filas):
    """(X, y) para filas del manifiesto de audio (columna `parte` + `indice`)."""
    emb = embeddings_audio()
    x = torch.cat(
        [
            emb[p][torch.as_tensor(g.indice.to_numpy())]
            for p, g in filas.groupby("parte", sort=False)
        ]
    )
    orden = np.concatenate([g.index.to_numpy() for _, g in filas.groupby("parte", sort=False)])
    pos = pd.Series(np.arange(len(orden)), index=orden)[
        filas.index
    ].to_numpy()  # Vuelve al orden de `filas`
    return x[torch.as_tensor(pos)], torch.as_tensor(filas.etiqueta.to_numpy(), dtype=torch.float32)
