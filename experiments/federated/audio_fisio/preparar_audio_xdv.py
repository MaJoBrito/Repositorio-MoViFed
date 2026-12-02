"""Construye cachés y particiones de hogares a partir de los embeddings YAMNet de XD-Violence."""

import json
import os

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/federated/audio_fisio"
RAIZ = ROOT
XDV_DIR = DATA_ROOT / "audio/xd_violence"
EMB_DIR = XDV_DIR / "embeddings"
MANIFEST_PATH = XDV_DIR / "manifiesto_xdviolence.json"

PARTICIONES_DIR = RAIZ / "experiments/preprocessing/homes"
MANIFIESTOS_DIR = PARTICIONES_DIR / "manifiestos"
CACHE_DIR = AQUI / "cache_audio_xdv"
from movifed.simulation.particiones_federadas import (
    K_LISTA,
    ALFAS,
    SEMILLA,
    dirichlet_por_etiqueta,
    estadisticas,
)  # noqa: E402


def _cargar_split(nombre):
    X = np.load(EMB_DIR / f"{nombre}_X.npy")
    y = np.load(EMB_DIR / f"{nombre}_y.npy")
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        windows = json.load(f)[nombre]
    assert len(X) == len(y) == len(windows), (
        f"{nombre}: {len(X)} embeddings, {len(y)} labels, {len(windows)} ventanas en el manifiesto "
        "-- no coinciden, revisa que embeddings y manifiesto sean de la misma corrida."
    )
    return X, y, windows


def _pool_y_cache(nombres):
    """Concatena los splits dados (en orden) y arma (pool_df, cache_dict). Cada video aporta un
    bloque contiguo de ventanas (así las arma `build_windows` en el notebook 1), así que basta con
    recorrer en orden y cortar por cambio de `path`."""
    Xs, ys, windows = [], [], []
    for nombre in nombres:
        X, y, w = _cargar_split(nombre)
        Xs.append(X)
        ys.append(y)
        windows.extend(w)
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)

    filas, offset_actual, path_actual, cuenta = [], 0, None, 0
    for i, w in enumerate(windows):
        if w["path"] != path_actual:
            if path_actual is not None:
                filas.append(
                    {
                        "archivo": os.path.basename(path_actual),
                        "label": label_actual,  # noqa: F821
                        "n_ventanas": cuenta,
                        "offset": offset_actual,
                    }
                )
            path_actual, label_actual, offset_actual, cuenta = w["path"], w["label"], i, 0
        else:
            assert w["label"] == label_actual, f"Video {w['path']} con etiquetas inconsistentes."  # noqa: F821
        cuenta += 1
    filas.append(
        {
            "archivo": os.path.basename(path_actual),
            "label": label_actual,  # noqa: F821
            "n_ventanas": cuenta,
            "offset": offset_actual,
        }
    )

    pool = pd.DataFrame(filas)
    assert pool.n_ventanas.sum() == len(X), "La suma de ventanas por video no cuadra con el total."
    cache = {
        "embeddings": torch.as_tensor(X, dtype=torch.float32),
        "labels": torch.as_tensor(y, dtype=torch.float32),
    }
    return pool, cache


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pool, cache_pool = _pool_y_cache(["train", "val"])
    test, cache_test = _pool_y_cache(["test"])
    print(
        f"Pool XD-Violence (train+val): {len(pool)} videos / {int(pool.n_ventanas.sum())} ventanas "
        f"(Violencia={int(pool[pool.label == 1].n_ventanas.sum())})"
    )
    print(
        f"Test XD-Violence (oficial):   {len(test)} videos / {int(test.n_ventanas.sum())} ventanas "
        f"(Violencia={int(test[test.label == 1].n_ventanas.sum())})"
    )

    pool[["archivo", "label", "n_ventanas"]].to_csv(
        PARTICIONES_DIR / "audio_xdv_archivos.csv", index=False
    )
    torch.save(cache_pool, CACHE_DIR / "pool_cache.pt")
    torch.save(cache_test, CACHE_DIR / "test_cache.pt")
    pool[["archivo", "offset", "n_ventanas"]].to_csv(CACHE_DIR / "indice_pool.csv", index=False)
    test[["archivo", "offset", "n_ventanas"]].to_csv(CACHE_DIR / "indice_test.csv", index=False)
    print(f"Caches guardados en {CACHE_DIR}")

    resumen = []
    pool_particion = pool[["archivo", "label", "n_ventanas"]]
    for K in K_LISTA:
        for alfa in ALFAS:
            rng = np.random.default_rng(
                SEMILLA + K * 1000 + int(alfa * 100) + 13
            )  # +13: offset propio, no choca con audio/video
            hogar, ok, intentos = dirichlet_por_etiqueta(pool_particion, K, alfa, rng)
            e = estadisticas(pool_particion, hogar, K, "audio_xdv")
            e.insert(0, "K", K)
            e.insert(1, "alfa", alfa)
            e["cumple_minimo"] = ok
            e["intentos"] = intentos
            resumen.append(e)
            out = pool_particion.copy()
            out["hogar"] = hogar
            out.to_csv(MANIFIESTOS_DIR / f"audio_xdv_K{K}_alfa{alfa:g}.csv", index=False)
            print(
                f"K={K:>2} alfa={alfa:>5g} audio_xdv: hogares {int(e.ventanas.min())}-{int(e.ventanas.max())} "
                f"ventanas, EMD media {e.emd.mean():.3f} máx {e.emd.max():.3f}, "
                f"mínimo {'OK' if ok else 'NO CUMPLE'} ({intentos} intentos)"
            )
    pd.concat(resumen).to_csv(MANIFIESTOS_DIR / "resumen_particiones_audio_xdv.csv", index=False)
    print(f"Manifiestos guardados en {MANIFIESTOS_DIR}")


if __name__ == "__main__":
    main()
