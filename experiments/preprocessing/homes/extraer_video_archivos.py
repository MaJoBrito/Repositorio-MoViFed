"""Agrupa el índice de ventanas por archivo para particionar hogares sin repartir ventanas de un
mismo origen.
"""

from pathlib import Path

import pandas as pd
import torch

from movifed.paths import ROOT, DATA_ROOT

RAIZ = ROOT
IDX = DATA_ROOT / "video/entrenamiento_previo" / "video_window_index_con_RLVS_cv.pt"


def main():
    v = torch.load(IDX, weights_only=False)
    filas = [
        (r, etiqueta, s, f"fold{k}")
        for k, fold in enumerate(v["fold_indices"])
        for (r, s, etiqueta) in fold
    ]
    filas += [(r, etiqueta, s, "test") for (r, s, etiqueta) in v["test_index"]]
    ventanas = pd.DataFrame(filas, columns=["ruta", "label", "inicio", "conjunto"])
    por_archivo = (
        ventanas.groupby("ruta")
        .agg(
            label=("label", "first"),
            n_ventanas=("inicio", "size"),
            conjunto=("conjunto", lambda s: ",".join(sorted(set(s)))),
            n_labels=("label", "nunique"),
        )
        .reset_index()
    )
    assert (por_archivo.n_labels == 1).all()
    por_archivo["archivo"] = por_archivo.ruta.map(lambda r: Path(r).name)
    por_archivo.drop(columns="n_labels").to_csv(
        ROOT / "experiments/preprocessing/homes" / "video_archivos.csv",
        index=False,
        encoding="utf-8",
    )
    print(
        por_archivo.assign(es_test=por_archivo.conjunto.eq("test"))
        .groupby(["es_test", "label"])
        .n_ventanas.agg(["size", "sum"])
    )
    print(
        "archivos con ventanas en más de un conjunto:", por_archivo.conjunto.str.contains(",").sum()
    )


if __name__ == "__main__":
    main()
