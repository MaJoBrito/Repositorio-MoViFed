"""Relaciona clips, embeddings y filas fisiológicas para construir las entradas de la fusión."""

import numpy as np
import pandas as pd
import torch

import configs.collected as C


def main():
    rng = np.random.default_rng(C.SEMILLA + 5)
    inv = pd.read_csv(C.SALIDA / "inventario_particion.csv")
    ventanas = pd.read_csv(C.SALIDA / "ventanas_unicas.csv")
    ventanas["idx_audio"] = np.arange(len(ventanas))
    emb = np.load(C.SALIDA / "audio_embeddings.npy")
    asign = pd.read_csv(C.SALIDA / "fisio_asignacion.csv")

    cols = [
        "hogar",
        "persona",
        "split",
        "archivo",
        "evento",
        "clase",
        "etiqueta",
        "perspectiva",
        "grupo",
        "md5",
    ]
    vf = (
        inv[cols]
        .merge(ventanas, on="md5")
        .sort_values(["hogar", "persona", "archivo", "inicio_frame"])
    )
    vf = vf.reset_index(drop=True)

    vf["fila_fisio"], vf["uso_fisio"] = -1, 0
    sin_fisio = 0
    for (persona, split, etiqueta), g in vf.groupby(["persona", "split", "etiqueta"]):
        pool = asign[
            (asign.persona == persona)
            & (asign.split == split)
            & (asign.riesgo_bin_true == etiqueta)
        ]
        filas = pool.fila_fisio.to_numpy()
        if len(filas) == 0:
            sin_fisio += len(g)
            continue
        orden, usos = [], {}
        while len(orden) < len(g):
            orden.extend(rng.permutation(filas))
        for i, f in zip(g.index, orden):
            usos[f] = usos.get(f, 0) + 1
            vf.loc[i, ["fila_fisio", "uso_fisio"]] = [f, usos[f]]
    vf.to_csv(C.SALIDA / "ventanas_fusion.csv", index=False, encoding="utf-8")

    torch.save(
        {
            "embeddings": torch.as_tensor(emb[vf.idx_audio.to_numpy()]),
            "labels": torch.tensor(vf.etiqueta.to_numpy(), dtype=torch.float32),
        },
        C.SALIDA / "audio_recoleccion_cache.pt",
    )

    print(f"Ventanas para la fusión: {len(vf)}  (únicas: {len(ventanas)})")
    print(
        vf.pivot_table(
            index="hogar",
            columns=["split", "clase"],
            values="clip_key",
            aggfunc="count",
            fill_value=0,
        ).to_string()
    )
    reuso = vf[vf.fila_fisio >= 0].groupby(["split", "etiqueta"]).uso_fisio.max()
    print("\nReutilización máxima de una fila fisiológica (split, etiqueta):")
    print(reuso.to_string())
    if sin_fisio:
        print(
            f"\nATENCIÓN: {sin_fisio} ventanas sin fila fisiológica de su clase (fila_fisio = -1)."
        )
    print(f"\nGuardado en {C.SALIDA}")


if __name__ == "__main__":
    main()
