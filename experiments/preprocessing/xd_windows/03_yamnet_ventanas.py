"""Obtiene embeddings YAMNet de 1024 dimensiones para las ventanas emparejadas de XD-Violence."""

import csv
import json
import os
import time
import wave
from collections import defaultdict

from movifed.paths import ROOT, DATA_ROOT, CACHE_ROOT

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

AQUI = ROOT / "experiments/preprocessing/xd_windows"
RAIZ = ROOT
D35 = DATA_ROOT / "audio/xd_violence"
WAV = D35 / "xdviolence_audio_16k"
YAMNET = D35 / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
DEST = CACHE_ROOT / "xdviolence" / "emparejado"
N, LOTE = 48000, 64


def leer_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    yam = tf.saved_model.load(str(YAMNET))

    @tf.function(input_signature=[tf.TensorSpec([None, N], tf.float32)])
    def embed_batch(ws):
        def _one(w):
            _, emb, _ = yam(w)
            return tf.reduce_mean(emb, axis=0)

        return tf.map_fn(_one, ws, fn_output_signature=tf.float32)

    filas = list(csv.DictReader(open(AQUI / "salida" / "ventanas.csv", encoding="utf-8")))
    por_video = defaultdict(list)
    for i, r in enumerate(filas):
        por_video[r["archivo"]].append((i, int(r["inicio_muestra_audio"])))
    # Embeddings del preprocesamiento recolectado.
    man = json.loads((D35 / "manifiesto_xdviolence.json").read_text(encoding="utf-8"))
    previos = {}
    for s in ("train", "val", "test"):
        _ = np.load(D35 / "embeddings" / f"{s}_X.npy", mmap_mode="r")
        for j, w in enumerate(man[s]):
            previos[(os.path.basename(w["path"]).replace(".wav", ".mp4"), int(w["start"]))] = (s, j)
    X35 = {s: np.load(D35 / "embeddings" / f"{s}_X.npy") for s in ("train", "val", "test")}

    out = np.lib.format.open_memmap(
        DEST / "yamnet_ventanas.npy.part", mode="w+", dtype=np.float32, shape=(len(filas), 1024)
    )
    difs, reus, t0, hechas = [], 0, time.time(), 0
    log = open(AQUI / "salida" / "yamnet_ventanas.log", "w", encoding="utf-8")
    for nv, (arch, ws) in enumerate(por_video.items()):
        y = leer_wav(WAV / arch.replace(".mp4", ".wav"))
        for b in range(0, len(ws), LOTE):
            lote = ws[b : b + LOTE]
            E = embed_batch(tf.constant(np.stack([y[s : s + N] for _, s in lote]))).numpy()
            for (i, s), e in zip(lote, E):
                k = previos.get((arch, s))
                if k is not None:
                    p = X35[k[0]][k[1]]
                    difs.append(float(np.abs(p - e).max()))
                    out[i] = p
                    reus += 1
                else:
                    out[i] = e
            hechas += len(lote)
        if nv % 50 == 0 or nv == len(por_video) - 1:
            log.write(
                f"{time.strftime('%H:%M:%S')} {nv + 1}/{len(por_video)} videos  {hechas}/{len(filas)} ventanas  "
                f"{time.time() - t0:.0f}s  reutilizadas {reus}\n"
            )
            log.flush()
    assert hechas == len(filas)
    out.flush()
    del out
    os.replace(DEST / "yamnet_ventanas.npy.part", DEST / "yamnet_ventanas.npy")
    d = np.array(difs)
    info = {
        "ventanas": len(filas),
        "reutilizadas_de_3.5": reus,
        "recalculadas": len(filas) - reus,
        "dif_abs_max_recalculo_vs_3.5": {
            "max": float(d.max()) if len(d) else None,
            "p99": float(np.percentile(d, 99)) if len(d) else None,
            "mediana": float(np.median(d)) if len(d) else None,
        },
        "segundos": time.time() - t0,
        "tensorflow": tf.__version__,
    }
    (AQUI / "salida" / "yamnet_reutilizacion.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(json.dumps(info))


if __name__ == "__main__":
    main()
