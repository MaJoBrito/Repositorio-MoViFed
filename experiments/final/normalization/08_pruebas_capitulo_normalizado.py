"""Actualiza los contrastes del capítulo con los escenarios del fisiológico normalizado y reaplica
Holm por familia.
"""

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/final/normalization"
from movifed.evaluation.statistics import holm  # noqa: E402

N22 = {"fedavg": "federado simple", "fedprox": "federado con control"}


def main():
    cap = pd.read_csv(AQUI.parent / "salida" / "pruebas_capitulo.csv")
    nv = pd.read_csv(AQUI / "salida" / "norm_esc_pruebas.csv")
    fams = {
        "3": "3. Global vs locales",
        "6": "6. Hogares incompletos (vs 0 %)",
        "7": "7. Caída intermitente (con vs sin caídas)",
    }
    sustituir = []
    for alg, nombre in (("FedAvg", "fedavg"), ("FedProx", "fedprox")):
        for met in ("AUC", "BA"):
            sustituir.append(
                (
                    fams["3"],
                    f"fisiológico, {N22[nombre]}: global vs locales",
                    met,
                    f"fisiológico 3A normalizado, {alg}: global vs locales",
                    met,
                )
            )
    for t in (20, 40, 60, 80):
        sustituir.append(
            (
                fams["6"],
                f"fisiológico, α = 1: {t}% sin la modalidad vs 0 %",
                "AUC",
                f"fisiológico 3A normalizado: {t}% sin la modalidad vs 0 %",
                "AUC",
            )
        )
    for met in ("AUC", "BA", "recall violencia"):
        sustituir.append((fams["7"], "fisiológico, α = 1", met, "fisiológico 3A normalizado", met))
    out = cap[cap.familia.isin(fams.values())].copy()
    for fam, comp, met, comp_n, met_n in sustituir:
        i = out.index[(out.familia == fam) & (out.comparacion == comp) & (out.metrica == met)]
        r = nv[nv.comparacion.eq(comp_n) & nv.metrica.eq(met_n)]
        assert len(i) == 1 and len(r) == 1, (fam, comp, met)
        r = r.iloc[0]
        for col in (
            "A",
            "B",
            "diferencia",
            "ic95_inf",
            "ic95_sup",
            "p_valor",
            "n_ventanas",
            "n_grupos",
        ):
            if col in r and pd.notna(r[col]):
                out.loc[i, col] = r[col]
        out.loc[i, "fuente_fila"] = "optimizacion/salida/norm_esc_pruebas.csv (3A normalizado)"
    out["p_holm_anterior"] = out.p_holm
    for _, i in out.groupby("familia").groups.items():
        p = out.loc[i, "p_valor"].to_numpy(dtype=float)
        ok = ~np.isnan(p)
        ph = np.ones(len(p))
        ph[ok] = holm(p[ok])
        out.loc[i, "p_holm"] = ph
    out["significativa"] = np.where(out.p_holm < 0.05, "sí", "no")
    out = out.drop(columns=[c for c in ("p_holm_capitulo", "significativa_capitulo") if c in out])
    out.to_csv(AQUI / "salida" / "norm_esc_pruebas_capitulo.csv", index=False)
    pd.set_option("display.width", 250)
    print(
        out[
            [
                "familia",
                "comparacion",
                "metrica",
                "A",
                "B",
                "diferencia",
                "p_valor",
                "p_holm_anterior",
                "p_holm",
                "significativa",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
