"""Carga ventanas audiovisuales y tablas fisiológicas según los manifiestos de cada hogar."""

import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/federated/audio_fisio"
RAIZ = ROOT
from movifed.utils.rutas_compatibilidad import identidad_ruta

MANIFIESTOS = RAIZ / "experiments/preprocessing/homes" / "manifiestos"

VIDEO_DIR = DATA_ROOT / "video/entrenamiento_previo"
VIDEO_CACHE_DIRS = [
    DATA_ROOT / "video/caches_seleccion" / "Selección Modelos Video" / "cache_clips_224" / "train",
    DATA_ROOT / "video/caches_seleccion" / "Selección Modelos Video" / "cache_clips_224" / "val",
    DATA_ROOT / "video/rlvs" / "cache_clips_224_train",
]
# Tabla por ventana con columnas: actor_id, las 11 features (FISIO_FEATURES) y riesgo_bin_true.
FISIO_FEATURES_CSV = (
    DATA_ROOT / "senales_fisiologicas/modelos_y_features" / "SEÑALES_FISIO" / "features_fisio.csv"
)
FISIO_FEATURES = [
    "eda_scl_mean",
    "eda_scl_slope",
    "eda_n_scr",
    "eda_scr_amp_mean",
    "eda_scr_amp_max",
    "eda_scr_latency",
    "ppg_hr_mean",
    "ppg_hr_max",
    "ppg_rmssd",
    "delta_eda_scl",
    "delta_ppg_hr",
]


# audio_xdv utiliza embeddings YAMNet de 1024 dimensiones y una cabeza entrenada con XD-Violence.
AUDIO_XDV_CACHE_DIR = AQUI / "cache_audio_xdv"
_CACHES_AUDIO_XDV = {}


def _cache_audio_xdv(nombre):
    if nombre not in _CACHES_AUDIO_XDV:
        _CACHES_AUDIO_XDV[nombre] = torch.load(
            AUDIO_XDV_CACHE_DIR / f"{nombre}_cache.pt", map_location="cpu", weights_only=True
        )
    return _CACHES_AUDIO_XDV[nombre]


def indice_audio_xdv():
    """DataFrame (archivo, offset, n_ventanas): posición de cada video dentro de pool_cache.pt."""
    return pd.read_csv(AUDIO_XDV_CACHE_DIR / "indice_pool.csv")


class AudioHogarXDV(Dataset):
    """Ventanas de un hogar, como embeddings de YAMNet ya extraídos (1024-d). El cache completo
    ya está en RAM, así que se copian los vectores del hogar directamente."""

    def __init__(self, filas_indice, max_ventanas=None, semilla=0):
        cache = _cache_audio_xdv("pool")
        embs, labels = [], []
        for r in filas_indice.itertuples():
            embs.append(cache["embeddings"][r.offset : r.offset + r.n_ventanas])
            labels.append(cache["labels"][r.offset : r.offset + r.n_ventanas])
        self.embs = torch.cat(embs)
        self.labels = torch.cat(labels)
        if max_ventanas and len(self.labels) > max_ventanas:
            sel = np.random.default_rng(semilla).permutation(len(self.labels))[:max_ventanas]
            self.embs, self.labels = self.embs[sel], self.labels[sel]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.embs[i], self.labels[i]


def audio_xdv_test(max_ventanas=None):
    c = _cache_audio_xdv("test")
    embs, labels = c["embeddings"], c["labels"]
    if max_ventanas and len(labels) > max_ventanas:
        sel = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))[:max_ventanas]
        embs, labels = embs[sel], labels[sel]
    return torch.utils.data.TensorDataset(embs, labels.float())


def _clave(path, start):
    return hashlib.md5(f"{identidad_ruta(path)}|{start}".encode()).hexdigest()


def _clip(path, start):
    k = _clave(path, start)
    local = os.environ.get(
        "MOVIFED_CACHE_VIDEO_LOCAL"
    )  # Se consulta aquí: puede definirse tras importar
    if local and (Path(local) / f"{k}.pt").exists():
        try:
            return torch.load(Path(local) / f"{k}.pt", weights_only=True)
        except Exception:  # Copia local aún en curso (archivo bloqueado o a medias): se usa Drive
            pass
    for d in VIDEO_CACHE_DIRS:
        p = d / f"{k}.pt"
        if p.exists():
            for intento in range(
                4
            ):  # Drive para escritorio a veces falla al leer bajo carga (Errno 22)
                try:
                    return torch.load(p, weights_only=True)
                except OSError:
                    if intento == 3:
                        raise
                    time.sleep(5 * (intento + 1))
    raise FileNotFoundError(f"sin cache de video para {path} @ {start}")


_INDICE_VIDEO = {}


def _ventanas_video():
    """{ruta_archivo: [(inicio, label), ...]} para el pool (folds) y lista del test."""
    if not _INDICE_VIDEO:
        v = torch.load(VIDEO_DIR / "video_window_index_con_RLVS_cv.pt", weights_only=False)
        por_archivo = {}
        for fold in v["fold_indices"]:
            for r, s, etiqueta in fold:
                por_archivo.setdefault(r, []).append((s, etiqueta))
        _INDICE_VIDEO["pool"], _INDICE_VIDEO["test"] = por_archivo, list(v["test_index"])
    return _INDICE_VIDEO


class VideoVentanas(Dataset):
    """Clips cacheados; en entrenamiento aplica volteo horizontal y variación de brillo."""

    def __init__(self, ventanas, entrenamiento=False):
        self.ventanas, self.entrenamiento = ventanas, entrenamiento  # [(ruta, inicio, label)]

    def __len__(self):
        return len(self.ventanas)

    def __getitem__(self, i):
        ruta, inicio, label = self.ventanas[i]
        clip = _clip(ruta, inicio).permute(3, 0, 1, 2).float() / 127.5 - 1.0
        if self.entrenamiento:
            if random.random() < 0.5:
                clip = torch.flip(clip, dims=[-1])
            if random.random() < 0.5:
                clip = torch.clamp(clip * (1.0 + (random.random() - 0.5) * 0.3), -1.0, 1.0)
        return clip, torch.tensor(float(label))


def video_hogar(archivos, max_ventanas=None, semilla=0):
    pool = _ventanas_video()["pool"]
    v = [(r, s, etiqueta) for r in archivos for (s, etiqueta) in pool[r]]
    if max_ventanas and len(v) > max_ventanas:
        v = random.Random(semilla).sample(v, max_ventanas)
    return VideoVentanas(v, entrenamiento=True)


def video_test(max_ventanas=None):
    t = _ventanas_video()["test"]
    t = [(r, s, etiqueta) for (r, s, etiqueta) in t]
    if max_ventanas and len(t) > max_ventanas:
        t = random.Random(0).sample(t, max_ventanas)
    return VideoVentanas(t)


def fisio_tabla():
    if not FISIO_FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"Falta {FISIO_FEATURES_CSV}: tabla por ventana con actor_id, las 11 features "
            f"{FISIO_FEATURES} y riesgo_bin_true. El repositorio solo tiene las probabilidades "
            f"out-of-fold, no las features, y sin ellas no se puede entrenar de forma federada."
        )
    return pd.read_csv(FISIO_FEATURES_CSV)


class TablaFisio(Dataset):
    def __init__(self, x, y):
        self.x, self.y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def clips_necesarios(K, alfa, max_ventanas_hogar, max_test, semilla):
    """Rutas (en Drive) de los clips que usará una corrida de video con submuestreo, para copiar
    solo esos a disco local. Replica exactamente la selección de video_hogar / video_test."""
    man = pd.read_csv(MANIFIESTOS / f"video_K{K}_alfa{alfa:g}.csv")
    ventanas = []
    for _, g in man.groupby("hogar"):
        ventanas += video_hogar(list(g.archivo), max_ventanas_hogar, semilla).ventanas
    ventanas += video_test(max_test).ventanas
    fuentes = []
    for r, s, _ in ventanas:
        k = _clave(r, s)
        for d in VIDEO_CACHE_DIRS:
            if (d / f"{k}.pt").exists():
                fuentes.append(d / f"{k}.pt")
                break
        else:
            raise FileNotFoundError(f"sin cache de video para {r} @ {s}")
    return fuentes
