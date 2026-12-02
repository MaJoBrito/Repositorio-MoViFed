"""Decodifica ventanas de video como clips uint8 de 45 cuadros RGB de 224 × 224."""

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

import configs.collected as C

FRAGMENTOS = C.LOCAL / "ventanas_video"  # Un CSV por archivo terminado (permite reanudar)


def clave_clip(md5, inicio):
    return hashlib.md5(f"{md5}|{inicio}".encode()).hexdigest()


def decodificar(ruta, gpu):
    cmd = [C.ffmpeg_exe(), "-v", "error"]
    if gpu:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-i",
        str(ruta),
        "-an",
        "-vf",
        f"fps={C.FPS},scale={C.RES}:{C.RES}:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-500:])
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, C.RES, C.RES, 3)


def procesar(md5, ruta, gpu):
    fragmento = FRAGMENTOS / f"{md5}.csv"
    if fragmento.exists():
        return pd.read_csv(fragmento), "ya estaba"
    usado = "gpu" if gpu else "cpu"
    try:
        frames = decodificar(ruta, gpu)
    except RuntimeError:
        if not gpu:
            raise
        frames, usado = decodificar(ruta, False), "cpu (falló NVDEC)"
    filas = []
    for inicio in C.inicios_ventana(len(frames)):
        clip = frames[inicio : inicio + C.FRAMES]
        relleno = len(clip) < C.FRAMES
        if relleno:  # Video de menos de 3 s: repite el último frame
            clip = np.concatenate([clip, np.repeat(clip[-1:], C.FRAMES - len(clip), axis=0)])
        clave = clave_clip(md5, inicio)
        destino = C.CLIPS_LOCAL / f"{clave}.pt"
        if not destino.exists():
            tmp = destino.with_suffix(".tmp")
            torch.save(
                torch.from_numpy(np.array(clip)), tmp
            )  # Copia: el buffer de ffmpeg es de solo lectura
            tmp.replace(destino)
        filas.append(
            {
                "clip_key": clave,
                "md5": md5,
                "inicio_frame": inicio,
                "inicio_s": round(inicio / C.FPS, 3),
                "n_frames_video": len(frames),
                "relleno": relleno,
            }
        )
    df = pd.DataFrame(filas)
    df.to_csv(fragmento, index=False)
    return df, usado


def nvdec_disponible(ruta_prueba):
    r = subprocess.run(
        [C.ffmpeg_exe(), "-hide_banner", "-hwaccels"], capture_output=True, text=True
    )
    if "cuda" not in r.stdout:
        return False
    try:
        subprocess.run(
            [
                C.ffmpeg_exe(),
                "-v",
                "error",
                "-hwaccel",
                "cuda",
                "-t",
                "1",
                "-i",
                str(ruta_prueba),
                "-f",
                "null",
                "-",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sin_gpu", action="store_true", help="decodificar en la CPU")
    p.add_argument("--hilos", type=int, default=3, help="videos decodificados en paralelo")
    a = p.parse_args()

    inv = pd.read_csv(C.SALIDA / "inventario.csv")
    unicos = inv[inv.incluido].drop_duplicates("md5")[["md5", "ruta_local", "duracion_s"]]
    C.CLIPS_LOCAL.mkdir(parents=True, exist_ok=True)
    FRAGMENTOS.mkdir(parents=True, exist_ok=True)
    gpu = not a.sin_gpu and nvdec_disponible(unicos.ruta_local.iloc[0])
    print(
        f"{len(unicos)} videos únicos ({unicos.duracion_s.sum() / 3600:.2f} h). "
        f"Decodificación: {'GPU (NVDEC)' if gpu else 'CPU'}",
        flush=True,
    )

    partes, errores, t0, hechos, seg_video = [], [], time.time(), 0, 0.0
    total_seg = unicos.duracion_s.fillna(0).sum()
    with ThreadPoolExecutor(a.hilos) as ex:
        futuros = {
            ex.submit(procesar, m, r, gpu): (m, r, d) for m, r, d in unicos.itertuples(index=False)
        }
        for f in as_completed(futuros):
            md5, ruta, dur = futuros[f]
            hechos += 1
            try:
                df, usado = f.result()
                partes.append(df)
                seg_video += dur or 0
            except Exception as err:
                errores.append((ruta, str(err)))
                usado = "ERROR"
            if hechos % 10 == 0 or hechos == len(unicos):
                trans = time.time() - t0
                resta = trans / max(seg_video, 1e-6) * (total_seg - seg_video)
                print(
                    f"  {hechos}/{len(unicos)}  {trans / 60:.1f} min  quedan ~{resta / 60:.0f} min  "
                    f"[{usado}]",
                    flush=True,
                )

    ventanas = pd.concat(partes).sort_values(["md5", "inicio_frame"])
    ventanas.to_csv(C.SALIDA / "ventanas_unicas.csv", index=False)
    print(
        f"\nVentanas únicas: {len(ventanas)}  (con relleno: {int(ventanas.relleno.sum())})  "
        f"en {(time.time() - t0) / 60:.1f} min"
    )
    if errores:
        print(f"{len(errores)} videos no se pudieron decodificar:")
        for ruta, err in errores:
            print(f"  {ruta}: {err}")
    print(f"Guardado: {C.SALIDA / 'ventanas_unicas.csv'}  |  clips en {C.CLIPS_LOCAL}")


if __name__ == "__main__":
    main()
