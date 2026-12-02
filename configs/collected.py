"""Ventanas audiovisuales y rutas del preprocesamiento recolectado.

Audio y video comparten ventanas de 3 s; el video usa 45 cuadros a 15 FPS y el audio, 16 kHz.
"""

import os
import shutil
from pathlib import Path

from movifed.paths import ROOT, DATA_ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/preprocessing/collected"
RAIZ = ROOT
VIDEOS_DRIVE = DATA_ROOT / "datos_recolectados/originales" / "Videos Finales"
FISIO_CSV = (
    DATA_ROOT / "senales_fisiologicas/modelos_y_features" / "SEÑALES_FISIO" / "features_fisio.csv"
)
YAMNET_DIR = (
    DATA_ROOT / "audio/xd_violence" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
)  # Modelo YAMNet/1 de TF-Hub.
SALIDA = AQUI / "salida"  # Manifiestos y embeddings externos.

LOCAL = Path(os.environ.get("MOVIFED_RECOLECCION_LOCAL", CACHE_ROOT / "recoleccion"))
VIDEOS_LOCAL = LOCAL / "videos"
CLIPS_LOCAL = LOCAL / "clips_224"  # Un .pt uint8 [45, 224, 224, 3] por ventana

SEMILLA = 20260926  # Misma semilla que la simulación federada
PERSONAS_POR_HOGAR = 3
PROPORCIONES = {"train": 0.6, "val": 0.2, "test": 0.2}
# La fusión de prueba utiliza los sujetos reservados de la partición fisiológica global.
ACTORES_TEST_FISIO = [7, 11, 16, 18]

FPS, FRAMES, RES = 15, 45, 224
HOP_FRAMES = FRAMES / 2  # 50 % de solapamiento (22.5 frames = 1.5 s)
SR, N_AUDIO = 16000, 48000


def inicios_ventana(n_frames):
    """Frame inicial (a 15 FPS) de cada ventana de 3 s. Videos de menos de 3 s: una ventana que se
    rellena repitiendo el último frame (como en el entrenamiento original)."""
    if n_frames < FRAMES:
        return [0]
    inicios, k = [], 0
    while (s := round(k * HOP_FRAMES)) + FRAMES <= n_frames:
        inicios.append(s)
        k += 1
    return inicios


def inicio_audio(inicio_frame):
    """Muestra de audio (16 kHz) que corresponde al frame inicial de la ventana de video."""
    return round(inicio_frame / FPS * SR)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("Falta ffmpeg: corre .\\configurar.ps1 (instala imageio-ffmpeg).")
        return exe
