"""Calcula huellas visuales para identificar videos previos de una misma fuente."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/preprocessing/video_groups"
RAIZ = ROOT
import movifed.modalities.video.esqueletos as E  # noqa: E402

N_FRAMES = 8
SALIDA = AQUI / "salida"


def recortar_bordes(gris, umbral=20):
    """Quita barras negras (filas/columnas con media < umbral): si no, los videos con pillarbox se
    parecen entre sí solo por las barras."""
    f, c = np.where(gris.mean(1) >= umbral)[0], np.where(gris.mean(0) >= umbral)[0]
    if len(f) < 8 or len(c) < 9:
        return gris
    return gris[f[0] : f[-1] + 1, c[0] : c[-1] + 1]


def dhash(gris):
    p = cv2.resize(recortar_bordes(gris), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((p[:, 1:] > p[:, :-1]).ravel())  # 8 bytes


def huella(ruta):
    cap = cv2.VideoCapture(str(ruta))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hs, ok_n = [], 0
    for k in range(N_FRAMES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * max(n, 1) / N_FRAMES))
        ok, fr = cap.read()
        if ok:
            hs.append(dhash(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
            ok_n += 1
        else:
            hs.append(np.zeros(8, np.uint8))
    w, h, fps = (
        cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
        cap.get(cv2.CAP_PROP_FPS),
    )
    cap.release()
    return np.stack(hs), ok_n, n, w, h, fps


def main():
    va = pd.read_csv(RAIZ / "experiments/preprocessing/homes" / "video_archivos.csv")
    va["origen"] = np.where(va.ruta.str.contains("RLVS"), "RLVS", "propio")
    va["local"] = [E.ruta_local_previa(r) for r in va.ruta]
    assert all(Path(p).exists() for p in va.local), "falta alguna copia local"
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(huella, va.local))
    H = np.stack([r[0] for r in res])  # [N, 8 frames, 8 bytes]
    va["frames_leidos"] = [r[1] for r in res]
    va["n_frames"], va["ancho"], va["alto"], va["fps"] = zip(*[r[2:] for r in res])
    np.savez_compressed(SALIDA / "huellas.npz", H=H, ruta=va.ruta.to_numpy())
    bits = np.unpackbits(H, axis=2).astype(np.uint8)  # [N, 8, 64]
    N = len(va)
    # Distancia frame a frame entre todos los pares: [N, N, 8, 8] por bloques
    filas = []
    B = bits.reshape(N, N_FRAMES, 64).astype(np.float32)
    for i in range(N):
        # Hamming(i_f, j_g) = sum bits xor = a + b - 2ab
        d = (
            B[i].sum(1)[None, :, None]
            + B.sum(2)[:, None, :]
            - 2 * np.einsum("fk,jgk->jfg", B[i], B)
        )  # [N, 8, 8]
        mejor = d.min(2)  # Cada frame de i contra el más parecido de j
        med = np.median(mejor, 1)
        for j in np.where(med <= 10)[0]:
            if j > i:
                filas.append((i, j, float(med[j]), float(mejor[j].mean())))
    pares = pd.DataFrame(filas, columns=["i", "j", "mediana_hamming", "media_hamming"])
    for c in ("archivo", "origen", "label", "conjunto"):
        pares[f"{c}_i"] = va[c].to_numpy()[pares.i]
        pares[f"{c}_j"] = va[c].to_numpy()[pares.j]
    pares.to_csv(SALIDA / "pares_casi_duplicados.csv", index=False)
    va.drop(columns=["local"]).to_csv(SALIDA / "videos_previos_meta.csv", index=False)
    print(f"{N} videos; pares con mediana <= 10: {len(pares)}")
    for u in (0, 2, 4, 6, 8, 10):
        s = pares[pares.mediana_hamming <= u]
        print(
            f"  <= {u:>2}: {len(s):>5} pares | RLVS-RLVS {((s.origen_i == 'RLVS') & (s.origen_j == 'RLVS')).sum():>5}"
            f" | propio-propio {((s.origen_i == 'propio') & (s.origen_j == 'propio')).sum():>5}"
            f" | RLVS-propio {(s.origen_i != s.origen_j).sum():>5}"
        )


if __name__ == "__main__":
    main()
