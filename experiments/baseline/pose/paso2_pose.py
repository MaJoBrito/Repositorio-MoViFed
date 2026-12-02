"""Extrae poses YOLOv8n-pose de los cuadros requeridos por las ventanas del maestro.

La decodificación y los lotes conservan el orden de los videos; la caché permite reanudar la
extracción.
"""

import logging
import queue
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import movifed.modalities.video.esqueletos as E

LOTE, HILOS_DECODIFICACION = 64, 4


def videos_y_frames():
    """[(id, fuente, ruta_local, frames_necesarios, etiqueta)] para todos los videos del maestro."""
    man = E.MA.cargar_manifiesto("video")
    unicas = pd.read_csv(E.MA.RECOLECCION / "ventanas_unicas.csv")
    inv = pd.read_csv(E.MA.RECOLECCION / "inventario.csv")
    ruta_md5 = dict(inv[inv.incluido].drop_duplicates("md5")[["md5", "ruta_local"]].values)
    inicio_clip = dict(zip(unicas.clip_key, zip(unicas.md5, unicas.inicio_frame)))
    frames, info = defaultdict(set), {}
    for r in man.drop_duplicates(["fuente", "clave"]).itertuples():
        if r.fuente == "previa":
            vid, ini = E.id_video("previa", r.ruta_previa), int(r.inicio_previa)
            info[vid] = ("previa", E.ruta_local_previa(r.ruta_previa), r.etiqueta)
        else:
            md5, ini = inicio_clip[r.clave]
            vid = E.id_video("recolectada", md5)
            info[vid] = ("recolectada", Path(ruta_md5[md5]), r.etiqueta)
        frames[vid].update(range(ini, ini + E.FRAMES))
    return [(v, *info[v][:2], frames[v], info[v][2]) for v in sorted(frames)]


def decodificar(ruta, necesarios, salida, vid, gpu):
    """Lee el video como flujo PPM (cada frame trae su ancho y alto) y pone en `salida` los frames
    necesarios. Corta la decodificación en cuanto pasa el último frame necesario."""
    import imageio_ffmpeg

    ultimo = max(necesarios)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error"]
    if gpu:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-i",
        str(ruta),
        "-an",
        "-t",
        f"{(ultimo + 2) / E.FPS:.3f}",
        "-vf",
        f"fps={E.FPS},scale='if(gt(iw,ih),{E.LADO},-2)':'if(gt(iw,ih),-2,{E.LADO})'",
        "-pix_fmt",
        "rgb24",
        "-f",
        "image2pipe",
        "-c:v",
        "ppm",
        "-",
    ]  # 8 bits fijo (los MOV HDR de 10 bits darían rgb48)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    leidos, j = 0, 0
    try:
        while j <= ultimo:
            magia = proc.stdout.readline()
            if not magia:
                break
            if magia.strip() != b"P6":
                raise RuntimeError(f"flujo PPM inesperado: {magia[:20]!r}")
            ancho, alto = map(int, proc.stdout.readline().split())
            if proc.stdout.readline().strip() != b"255":  # 8 bits por canal
                raise RuntimeError("el flujo PPM no es de 8 bits")
            datos = proc.stdout.read(ancho * alto * 3)
            if len(datos) < ancho * alto * 3:
                break
            if j in necesarios:
                rgb = np.frombuffer(datos, np.uint8).reshape(alto, ancho, 3)
                salida.put((vid, j, np.ascontiguousarray(rgb[..., ::-1])))  # YOLO espera BGR
            leidos, j = leidos + 1, j + 1
    finally:
        proc.kill()
        _, err = proc.communicate()
    return leidos, err.decode("utf-8", "replace").strip()


def main():
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    from ultralytics import YOLO
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["previa", "recolectada"], help="procesar solo una fuente")
    a = ap.parse_args()
    E.POSES.mkdir(parents=True, exist_ok=True)
    trabajos = [t for t in videos_y_frames() if a.solo is None or t[1] == a.solo]
    pendientes = [t for t in trabajos if not (E.POSES / f"{t[0]}.npz").exists()]
    n_frames = sum(len(t[3]) for t in pendientes)
    print(
        f"{len(trabajos)} videos ({sum(len(t[3]) for t in trabajos)} frames necesarios); "
        f"pendientes: {len(pendientes)} videos, {n_frames} frames",
        flush=True,
    )
    modelo = YOLO(str(E.YOLO_PESOS) if E.YOLO_PESOS.exists() else "yolov8n-pose.pt")

    cola = queue.Queue(maxsize=4 * LOTE)
    resultados = defaultdict(dict)  # Vid -> {frame: (kp, cajas, alto, ancho)}
    terminados, errores = {}, []
    info = {t[0]: t for t in pendientes}

    def productor(t):
        vid, _, ruta, necesarios, _ = t
        try:
            if not ruta.exists():
                raise FileNotFoundError(f"no existe {ruta} (¿corrió el paso 1?)")
            leidos, err = decodificar(ruta, necesarios, cola, vid, gpu=True)
            if leidos == 0 or err:  # NVDEC no soporta algunos códecs (p. ej. avi viejos): CPU.
                leidos, err = decodificar(
                    ruta, necesarios, cola, vid, gpu=False
                )  # Los frames repetidos se sobrescriben
            if leidos == 0:  # No se guarda: relanzar lo vuelve a intentar
                raise RuntimeError(f"no se pudo decodificar ningún frame: {err[-300:]}")
            cola.put(("FIN", vid, leidos))
        except Exception as err:
            cola.put(("ERROR", vid, str(err)))

    def guardar(vid):
        r = resultados.pop(vid)
        fs = np.array(sorted(r), np.int32)
        kp = np.zeros((len(fs), E.MAX_PERSONAS_GUARDADAS, 17, 3), np.float32)
        cajas = np.zeros((len(fs), E.MAX_PERSONAS_GUARDADAS, 5), np.float32)
        for i, f in enumerate(fs):
            k, c = r[f][0], r[f][1]
            kp[i, : len(k)], cajas[i, : len(c)] = k, c
        dims = r[fs[0]][2:] if len(fs) else (0, 0)
        tmp = E.POSES / f"{vid}.tmp.npz"
        np.savez_compressed(
            tmp,
            frames=fs,
            kp=kp.astype(np.float16),
            cajas=cajas,
            alto=dims[0],
            ancho=dims[1],
            leidos=terminados[vid],
        )
        tmp.replace(E.POSES / f"{vid}.npz")

    t0, hechos, frames_hechos = time.time(), 0, 0
    lote = []

    def procesar(lote):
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

    with ThreadPoolExecutor(HILOS_DECODIFICACION) as ex:
        for t in pendientes:
            ex.submit(productor, t)
        while hechos + len(errores) < len(pendientes):
            item = cola.get()
            if item[0] in ("FIN", "ERROR"):
                if lote:  # Sus frames pueden estar en el lote en curso
                    procesar(lote)
                    frames_hechos += len(lote)
                    lote = []
                if item[0] == "ERROR":
                    errores.append((info[item[1]][2], item[2]))
                    resultados.pop(item[1], None)
                    continue
                terminados[item[1]] = item[2]
                guardar(item[1])
                hechos += 1
                if hechos % 100 == 0 or hechos == len(pendientes):
                    s = time.time() - t0
                    print(
                        f"  {hechos}/{len(pendientes)} videos  {frames_hechos} frames  "
                        f"{frames_hechos / max(s, 1e-6):.0f} frames/s  quedan ~{s / max(frames_hechos, 1) * (n_frames - frames_hechos) / 60:.0f} min",
                        flush=True,
                    )
                continue
            lote.append(item)
            if len(lote) >= LOTE:
                procesar(lote)
                frames_hechos += len(lote)
                lote = []

    if errores:
        for r, e in errores[:10]:
            print(f"ERROR {r}: {e[-300:]}")
        if len(errores) > 10:
            print(f"... y {len(errores) - 10} errores más")
    calidad(trabajos)
    if errores:
        raise SystemExit(f"{len(errores)} videos con error; relanzar procesa solo los que faltan.")
    print(f"Listo: {len(pendientes)} videos en {(time.time() - t0) / 60:.1f} min")


def calidad(trabajos):
    """Personas detectadas por frame (con confianza >= CONF_MIN), por fuente y clase."""
    filas = []
    for vid, fuente, _, necesarios, etiqueta in trabajos:
        f = E.POSES / f"{vid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        n = (z["cajas"][..., 4] >= E.CONF_MIN).sum(1)
        filas.append(
            {
                "fuente": fuente,
                "clase": "V" if etiqueta else "N",
                "frames": len(n),
                "frames_faltantes": len(necesarios) - len(n),
                "0": int((n == 0).sum()),
                "1": int((n == 1).sum()),
                "2+": int((n >= 2).sum()),
            }
        )
    df = pd.DataFrame(filas)
    t = df.groupby(["fuente", "clase"])[["frames", "frames_faltantes", "0", "1", "2+"]].sum()
    for c in ("0", "1", "2+"):
        t[f"% {c} personas"] = (100 * t[c] / t.frames).round(1)
    E.SALIDA.mkdir(exist_ok=True)
    t.to_csv(E.SALIDA / "calidad_pose.csv")
    print("\nDetección de personas por frame:\n" + t.to_string())


if __name__ == "__main__":
    main()
