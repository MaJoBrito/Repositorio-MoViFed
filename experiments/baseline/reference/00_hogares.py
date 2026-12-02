"""Construye hogares para las referencias entrenadas sin los audiovisuales recolectados."""

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/baseline/reference"
RAIZ = ROOT
from movifed.simulation.particiones_federadas import dirichlet_por_etiqueta, estadisticas  # noqa: E402

K, ALFA, SEMILLA = 10, 1.0, 20260926


def main():
    (AQUI / "salida").mkdir(exist_ok=True)
    ven = pd.read_csv(RAIZ / "experiments/preprocessing/xd_windows" / "salida" / "ventanas.csv")
    tr = ven[ven.split == "train"]
    pool = (
        tr.groupby("archivo", sort=True)
        .agg(label=("label", "first"), n_ventanas=("k", "size"))
        .reset_index()
    )
    hogar, ok, intentos = dirichlet_por_etiqueta(pool, K, ALFA, np.random.default_rng(SEMILLA))
    pool["hogar"] = hogar
    pool.to_csv(AQUI / "salida" / "hogares_xd.csv", index=False)
    e = estadisticas(pool, hogar, K, "xd")
    rwf = pd.read_csv(
        RAIZ
        / "experiments/preprocessing/video_groups"
        / "salida"
        / "manifiestos"
        / "video_K10_alfa1.csv"
    )
    r = rwf.groupby("hogar").agg(
        rwf_archivos=("archivo", "size"),
        rwf_ventanas=("n_ventanas", "sum"),
        rwf_ventanas_fight=("label", lambda s: int((s * rwf.loc[s.index, "n_ventanas"]).sum())),
    )
    e = e.merge(r, left_on="hogar", right_index=True)
    e["cumple_minimo_xd"], e["intentos"] = ok, intentos
    e.to_csv(AQUI / "salida" / "hogares_resumen.csv", index=False)
    print(e.round(3).to_string())
    print(f"mínimo de 5. {'OK' if ok else 'NO CUMPLE'} en {intentos} intentos")


if __name__ == "__main__":
    main()
