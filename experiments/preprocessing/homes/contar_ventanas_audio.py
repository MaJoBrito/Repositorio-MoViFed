"""Cuenta ventanas de audio desde el tamaño de los WAV y contrasta el supuesto con una muestra de
cabeceras.

Conserva la conversión desde 44.1 kHz y el supuesto de cabecera PCM de 44 bytes.
"""

import glob
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf

from movifed.paths import ROOT, DATA_ROOT

RAIZ = ROOT
DATA = DATA_ROOT / "video/rwf2000_y_sinteticos" / "Data Sintetica Audio" / "Dataser Original Audio"
SR, VENT, HOP = 16000, 48000, 24000
SR_ORIG, BYTES_CABECERA = 44100, 44
N_MUESTRA_VERIF = 150


def ventanas_desde_frames(frames, sr_orig):
    n = math.ceil(frames * SR / sr_orig)  # Longitud tras remuestrear a 16 kHz
    return 1 if n < VENT else (n - VENT) // HOP + 1


def ventanas_desde_tamano(ruta):
    return ventanas_desde_frames((os.path.getsize(ruta) - BYTES_CABECERA) // 2, SR_ORIG)


def ventanas_desde_cabecera(ruta):
    info = sf.info(ruta)
    return ventanas_desde_frames(info.frames, info.samplerate), (
        info.samplerate,
        info.channels,
        info.subtype,
    )


def main():
    filas = []
    for conjunto in ("entrenamiento", "prueba"):
        for clase, label in (("NonFight", 0), ("Fight", 1)):
            for f in glob.glob(f"{DATA}/{conjunto}/{clase}/*.wav") + glob.glob(
                f"{DATA}/{conjunto}/{clase}/*.mp3"
            ):
                filas.append((f, clase, label, conjunto))
    print(f"{len(filas)} archivos", flush=True)
    df = pd.DataFrame(filas, columns=["ruta", "clase", "label", "carpeta_original"])
    df["n_ventanas"] = df.ruta.map(ventanas_desde_tamano)
    df["archivo"] = df.ruta.map(lambda r: Path(r).name)

    random.seed(0)
    muestra = random.sample(list(df.ruta), N_MUESTRA_VERIF)
    with ThreadPoolExecutor(32) as ex:
        reales = list(ex.map(ventanas_desde_cabecera, muestra))
    formatos = {fmt for _, fmt in reales}
    dif = sum(1 for r, (n, _) in zip(muestra, reales) if n != df.set_index("ruta").n_ventanas[r])
    print(
        f"Verificación en {N_MUESTRA_VERIF} archivos al azar: formatos={formatos}; "
        f"cuentas distintas={dif}",
        flush=True,
    )
    df.to_csv(
        ROOT / "experiments/preprocessing/homes" / "audio_archivos.csv",
        index=False,
        encoding="utf-8",
    )
    print(df.groupby(["carpeta_original", "clase"]).n_ventanas.agg(["size", "sum"]), flush=True)


if __name__ == "__main__":
    main()
