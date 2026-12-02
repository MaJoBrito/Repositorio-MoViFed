"""Construye características de pose para las ventanas emparejadas de XD-Violence."""

import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/preprocessing/xd_windows"
import movifed.modalities.video.esqueletos as E  # noqa: E402

LOCAL = CACHE_ROOT / "xdviolence"
DEST = LOCAL / "emparejado"


def una(args):
    split, vid, inicios = args
    z = np.load(LOCAL / "poses" / split / f"{vid}.npz")
    fs, kp, cajas = z["frames"], z["kp"].astype(np.float32), z["cajas"]
    pos = {int(f): k for k, f in enumerate(fs)}
    out = []
    for ini in inicios:
        sel, ult = [], None
        for f in range(ini, ini + E.FRAMES):
            if f in pos:
                ult = pos[f]
            sel.append(ult)
        disp = [k for k in sel if k is not None]
        if not disp:  # Ventana sin ninguna pose: la pose anterior más cercana
            antes = [k for f, k in pos.items() if f < ini]
            disp = [max(antes)] if antes else [0]
        sel = [k if k is not None else disp[0] for k in sel]
        out.append(E.caracteristicas_ventana(kp[sel], cajas[sel]).astype(np.float16))
    return np.stack(out)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ven = pd.read_csv(AQUI / "salida" / "ventanas.csv")
    trabajos = [
        (g.split_oficial.iloc[0], vid, g.inicio_frame15.tolist())
        for vid, g in ven.groupby("id", sort=False)
    ]
    assert (ven.groupby("id", sort=False).ngroup().diff().fillna(0) >= 0).all(), (
        "ventanas.csv no está agrupado por video"
    )
    X = np.lib.format.open_memmap(
        DEST / "pose_ventanas.npy.part",
        mode="w+",
        dtype=np.float16,
        shape=(len(ven), E.FRAMES, 179),
    )
    t0, i = time.time(), 0
    with (
        Pool(max(1, os.cpu_count() - 4)) as p,
        open(AQUI / "salida" / "pose_ventanas.log", "w", encoding="utf-8") as log,
    ):
        for n, b in enumerate(p.imap(una, trabajos, chunksize=4)):
            X[i : i + len(b)] = b
            i += len(b)
            if n % 100 == 0 or n == len(trabajos) - 1:
                log.write(
                    f"{time.strftime('%H:%M:%S')} {n + 1}/{len(trabajos)} videos  {i}/{len(ven)} ventanas  {time.time() - t0:.0f}s\n"
                )
                log.flush()
    assert i == len(ven)
    assert np.isfinite(X[::997].astype(np.float32)).all()
    X.flush()
    del X
    os.replace(DEST / "pose_ventanas.npy.part", DEST / "pose_ventanas.npy")
    print(f"Listo: {i} ventanas en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
