"""Asigna participantes a hogares para los escenarios del segundo caso."""

import numpy as np
import pandas as pd

import experiments.second_case.comun as CM


def main():
    df, mods, X, Y, P = CM.cargar_datos()
    CM.MANIFIESTOS.mkdir(parents=True, exist_ok=True)
    participantes = sorted(np.unique(P))
    conteo = (
        df.groupby("participante")[[f"{m}__disponible" for m in mods]]
        .sum()
        .rename(columns=lambda c: "n_" + c.split("__")[0])
    )
    conteo["n_ventanas"] = df.groupby("participante").size()
    print(f"{len(participantes)} participantes, {len(df)} ventanas, modalidades {mods}")
    rng = np.random.default_rng(CM.SEMILLA)
    for K in (15, 5, 3):
        if K == len(participantes):
            asign = {p: f"H{p}" for p in participantes}
        else:
            orden = rng.permutation(participantes)
            asign = {
                p: f"H{k + 1:02d}"
                for k, grupo in enumerate(np.array_split(orden, K))
                for p in grupo
            }
        man = pd.DataFrame({"participante": list(asign), "hogar": list(asign.values())}).join(
            conteo, on="participante"
        )
        man = man.sort_values(["hogar", "participante"])
        ruta = CM.MANIFIESTOS / f"hogares_K{K}.csv"
        man.to_csv(ruta, index=False)
        res = man.groupby("hogar")[["n_ventanas"] + [f"n_{m}" for m in mods]].sum()
        res["participantes"] = man.groupby("hogar").participante.apply(" ".join)
        print(f"\nK = {K} → {ruta.name}\n{res.to_string()}")


if __name__ == "__main__":
    main()
