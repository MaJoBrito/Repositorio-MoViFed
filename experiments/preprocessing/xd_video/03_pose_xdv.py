"""Extrae poses de los videos XD-Violence con la decodificación y los lotes del preprocesamiento de
pose.
"""

import argparse
import csv
import hashlib
import logging
import math
import queue
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from movifed.paths import DATA_ROOT, CACHE_ROOT

AQUI = DATA_ROOT / "video/xd_violence"
import movifed.modalities.video.esqueletos as E  # noqa: E402
import experiments.baseline.pose.paso2_pose as P2  # noqa: E402

LOCAL = CACHE_ROOT / "xdviolence"


def inconsistentes():
    """Archivos que el servidor entrega con otro tamaño que el de la API (02_ los excluye)."""
    f = AQUI / "salida" / "inconsistentes_servidor.csv"
    return (
        {
            linea.split(",")[1]
            for linea in f.read_text(encoding="utf-8").splitlines()
            if linea.strip()
        }
        if f.exists()
        else set()
    )


def seleccion(split):
    """Archivos que 02_descargar_videos.py descarga para ese split (mismo criterio), sin los inconsistentes."""
    fuera = inconsistentes()
    filas = [
        r
        for r in csv.DictReader(open(AQUI / "salida" / "inventario_mp4.csv", encoding="utf-8"))
        if r["rel"] not in fuera
    ]
    if split == "test":
        return [
            r for r in filas if r["split"] == "test" and (r["normal"] == "1" or r["amplio"] == "1")
        ]
    viol = [r for r in filas if r["split"] == "train" and r["amplio"] == "1"]
    el = {
        r["rel"]
        for r in csv.DictReader(
            open(AQUI / "salida" / "normales_train_elegidos.csv", encoding="utf-8")
        )
    }
    return viol + [r for r in filas if r["split"] == "train" and r["rel"] in el]


def completo(r):
    p = AQUI / "videos" / r["split"] / r["rel"]
    return p.exists() and p.stat().st_size == int(r["bytes"])


def duracion(ruta):
    import imageio_ffmpeg

    err = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(ruta)], capture_output=True
    ).stderr.decode("utf-8", "replace")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], required=True)
    ap.add_argument("--esperar", action="store_true")
    a = ap.parse_args()
    sel = seleccion(a.split)
    while a.esperar and not all(
        completo(r) for r in seleccion(a.split)
    ):  # Se relee: puede haber inconsistentes nuevos
        sel = seleccion(a.split)
        print(
            time.strftime("%H:%M:%S"),
            f"esperando descarga: {sum(completo(r) for r in sel)}/{len(sel)}",
            flush=True,
        )
        time.sleep(60)
    sel = seleccion(a.split)
    faltan = [r["rel"] for r in sel if not completo(r)]
    if faltan:
        raise SystemExit(f"faltan {len(faltan)} descargas de {a.split}, p. ej. {faltan[:3]}")
    dest = LOCAL / "poses" / a.split
    dest.mkdir(parents=True, exist_ok=True)

    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    from ultralytics import YOLO

    trabajos = []
    for r in sel:
        ruta = AQUI / "videos" / r["split"] / r["rel"]
        trabajos.append((hashlib.md5(r["rel"].encode()).hexdigest(), r, ruta))
    pendientes = [t for t in trabajos if not (dest / f"{t[0]}.npz").exists()]
    print(
        f"{time.strftime('%H:%M:%S')} {len(trabajos)} videos; pendientes {len(pendientes)}",
        flush=True,
    )
    modelo = YOLO(str(E.YOLO_PESOS) if E.YOLO_PESOS.exists() else "yolov8n-pose.pt")
    cola = queue.Queue(maxsize=4 * P2.LOTE)
    resultados, terminados, errores = defaultdict(dict), {}, []

    def productor(t):
        vid, r, ruta = t
        try:
            necesarios = range(
                0, math.ceil(duracion(ruta) * E.FPS) + 2
            )  # Todos los frames a 15 FPS
            leidos, err = P2.decodificar(ruta, necesarios, cola, vid, gpu=True)
            if leidos == 0 or err:
                leidos, err = P2.decodificar(ruta, necesarios, cola, vid, gpu=False)
            if leidos == 0:
                raise RuntimeError(f"no se pudo decodificar ningún frame: {err[-300:]}")
            cola.put(("FIN", vid, leidos))
        except Exception as e:
            cola.put(("ERROR", vid, str(e)))

    def guardar(vid):  # Formato de poses compartido con la referencia PoseTCN.
        r = resultados.pop(vid)
        fs = np.array(sorted(r), np.int32)
        kp = np.zeros((len(fs), E.MAX_PERSONAS_GUARDADAS, 17, 3), np.float32)
        cajas = np.zeros((len(fs), E.MAX_PERSONAS_GUARDADAS, 5), np.float32)
        for i, f in enumerate(fs):
            k, c = r[f][0], r[f][1]
            kp[i, : len(k)], cajas[i, : len(c)] = k, c
        dims = r[fs[0]][2:] if len(fs) else (0, 0)
        tmp = dest / f"{vid}.tmp.npz"
        np.savez_compressed(
            tmp,
            frames=fs,
            kp=kp.astype(np.float16),
            cajas=cajas,
            alto=dims[0],
            ancho=dims[1],
            leidos=terminados[vid],
        )
        tmp.replace(dest / f"{vid}.npz")

    def procesar(lote):  # Se conserva la configuración del extractor de poses de referencia.
        res = modelo.predict(
            [x[2] for x in lote], imgsz=E.LADO, half=True, verbose=False, device=0, conf=E.CONF_MIN
        )
        for (vid, j, img), rr in zip(lote, res):
            kp = (
                rr.keypoints.data.cpu().numpy()
                if rr.keypoints is not None
                else np.zeros((0, 17, 3))
            )
            cj = np.concatenate(
                [rr.boxes.xyxy.cpu().numpy(), rr.boxes.conf.cpu().numpy()[:, None]], 1
            )
            orden = np.argsort(-cj[:, 4])[: E.MAX_PERSONAS_GUARDADAS]
            resultados[vid][j] = (kp[orden], cj[orden], img.shape[0], img.shape[1])

    t0, hechos, nf, lote = time.time(), 0, 0, []
    with ThreadPoolExecutor(P2.HILOS_DECODIFICACION) as ex:
        for t in pendientes:
            ex.submit(productor, t)
        while hechos + len(errores) < len(pendientes):
            item = cola.get()
            if item[0] in ("FIN", "ERROR"):
                if lote:
                    procesar(lote)
                    nf += len(lote)
                    lote = []
                if item[0] == "ERROR":
                    errores.append((item[1], item[2]))
                    resultados.pop(item[1], None)
                    continue
                terminados[item[1]] = item[2]
                guardar(item[1])
                hechos += 1
                if hechos % 20 == 0 or hechos == len(pendientes):
                    print(
                        f"  {time.strftime('%H:%M:%S')} {hechos}/{len(pendientes)} videos  {nf} frames  "
                        f"{nf / max(time.time() - t0, 1e-6):.0f} frames/s",
                        flush=True,
                    )
                continue
            lote.append(item)
            if len(lote) >= P2.LOTE:
                procesar(lote)
                nf += len(lote)
                lote = []

    filas = []
    for vid, r, ruta in trabajos:
        f = dest / f"{vid}.npz"
        if f.exists():
            z = np.load(f)
            n = (z["cajas"][..., 4] >= E.CONF_MIN).sum(1)
            filas.append(
                dict(
                    id=vid,
                    split=r["split"],
                    rel=r["rel"],
                    codigos=r["codigos"],
                    frames=len(n),
                    alto=int(z["alto"]),
                    ancho=int(z["ancho"]),
                    f0=int((n == 0).sum()),
                    f1=int((n == 1).sum()),
                    f2=int((n >= 2).sum()),
                )
            )
    with open(AQUI / "salida" / f"poses_{a.split}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    for vid, e in errores:
        print("ERROR", vid, e[-300:])
    print(
        f"Listo: {hechos} videos, {nf} frames en {(time.time() - t0) / 60:.1f} min; errores {len(errores)}"
    )
    if errores:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
