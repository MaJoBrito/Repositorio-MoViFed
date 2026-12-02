"""Extrae embeddings YAMNet de las mismas ventanas temporales que los clips de video."""

import subprocess
import time

import numpy as np
import pandas as pd
import tensorflow as tf

import configs.collected as C


def audio_16k(ruta):
    r = subprocess.run(
        [
            C.ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(ruta),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(C.SR),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if r.returncode != 0:
        return None
    return np.frombuffer(r.stdout, np.float32)


def main():
    ventanas = pd.read_csv(C.SALIDA / "ventanas_unicas.csv")
    inv = pd.read_csv(C.SALIDA / "inventario.csv")
    ruta_de = dict(inv[inv.incluido].drop_duplicates("md5")[["md5", "ruta_local"]].values)

    yamnet = tf.saved_model.load(str(C.YAMNET_DIR))

    @tf.function(input_signature=[tf.TensorSpec([C.N_AUDIO], tf.float32)])
    def embedding(w):
        _, emb, _ = yamnet(w)
        return tf.reduce_mean(emb, axis=0)

    emb = np.zeros((len(ventanas), 1024), np.float32)
    info, t0 = [], time.time()
    grupos = list(ventanas.groupby("md5", sort=False))
    for i, (md5, g) in enumerate(grupos, 1):
        y = audio_16k(ruta_de[md5])
        info.append(
            {
                "md5": md5,
                "tiene_audio": y is not None and len(y) > 0,
                "muestras": 0 if y is None else len(y),
            }
        )
        if y is None or len(y) == 0:  # Sin pista de audio: la ventana queda en silencio
            y = np.zeros(C.N_AUDIO, np.float32)
        for fila, inicio in zip(g.index, g.inicio_frame):
            s = C.inicio_audio(inicio)
            w = y[s : s + C.N_AUDIO]
            if len(w) < C.N_AUDIO:
                w = np.pad(w, (0, C.N_AUDIO - len(w)))
            emb[fila] = embedding(tf.constant(w)).numpy()
        if i % 25 == 0 or i == len(grupos):
            print(f"  {i}/{len(grupos)} videos  {(time.time() - t0) / 60:.1f} min", flush=True)

    np.save(C.SALIDA / "audio_embeddings.npy", emb)
    info = pd.DataFrame(info)
    info.to_csv(C.SALIDA / "audio_por_video.csv", index=False)
    print(
        f"\nEmbeddings: {emb.shape}  |  videos sin audio: {int((~info.tiene_audio).sum())}  |  "
        f"{(time.time() - t0) / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
