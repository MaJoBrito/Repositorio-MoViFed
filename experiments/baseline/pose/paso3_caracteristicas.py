"""Construye características de pose por ventana y el índice que relaciona cada fila con su video."""

import time

import numpy as np
import pandas as pd

import movifed.modalities.video.esqueletos as E


def main():
    t0 = time.time()
    man = (
        E.MA.cargar_manifiesto("video").drop_duplicates(["fuente", "clave"]).reset_index(drop=True)
    )
    unicas = pd.read_csv(E.MA.RECOLECCION / "ventanas_unicas.csv")
    inicio_clip = dict(zip(unicas.clip_key, zip(unicas.md5, unicas.inicio_frame)))
    X = np.zeros((len(man), E.FRAMES, E.num_caracteristicas()), np.float16)
    filas, cache = [], {}
    for i, r in enumerate(man.itertuples()):
        if r.fuente == "previa":
            vid, ini = E.id_video("previa", r.ruta_previa), int(r.inicio_previa)
        else:
            md5, ini = inicio_clip[r.clave]
            vid = E.id_video("recolectada", md5)
        if vid not in cache:
            if len(cache) > 64:
                cache.clear()
            z = np.load(E.POSES / f"{vid}.npz")
            cache[vid] = (z["frames"], z["kp"].astype(np.float32), z["cajas"])
        fs, kp, cajas = cache[vid]
        pos = {f: k for k, f in enumerate(fs)}
        idx, ultimo = [], None
        for f in range(ini, ini + E.FRAMES):
            if f in pos:
                ultimo = pos[f]
            idx.append(ultimo)
        disponibles = [k for k in idx if k is not None]
        if not disponibles:  # Ventana sin ningún frame decodificado
            filas.append(
                {
                    "fuente": r.fuente,
                    "clave": r.clave,
                    "etiqueta": r.etiqueta,
                    "sin_frames": True,
                    "f0": E.FRAMES,
                    "f1": 0,
                    "f2": 0,
                }
            )
            continue
        idx = [
            k if k is not None else disponibles[0] for k in idx
        ]  # Huecos al inicio: primer frame disponible
        kpv, cjv = kp[idx], cajas[idx]
        X[i] = E.caracteristicas_ventana(kpv, cjv)
        n = (cjv[..., 4] >= E.CONF_MIN).sum(1)
        filas.append(
            {
                "fuente": r.fuente,
                "clave": r.clave,
                "etiqueta": r.etiqueta,
                "sin_frames": False,
                "f0": int((n == 0).sum()),
                "f1": int((n == 1).sum()),
                "f2": int((n >= 2).sum()),
            }
        )
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(man)} ventanas  {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(X.astype(np.float32)).all(), "hay valores no finitos en las características"
    idx = pd.DataFrame(filas)
    np.save(E.LOCAL / "caracteristicas.npy", X)
    E.SALIDA.mkdir(exist_ok=True)
    idx.to_csv(E.SALIDA / "caracteristicas_indice.csv", index=False)
    t = idx.groupby(["fuente", "etiqueta"])[["f0", "f1", "f2"]].sum()
    t = (100 * t.div(t.sum(1), axis=0)).round(1)
    t.columns = ["% frames sin personas", "% con 1", "% con 2+"]
    print(
        f"\n{len(man)} ventanas, F = {E.num_caracteristicas()}, sin frames: {int(idx.sin_frames.sum())}"
    )
    print(t.to_string())
    print(f"Listo en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
