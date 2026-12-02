"""Calcula EMD por hogar y su relación con el desempeño del modelo local."""

import matplotlib

from movifed.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

AQUI = ROOT / "experiments/resource_profiling/emd_fitres"
RAIZ = ROOT
SALIDA = AQUI / "salida"
MAESTRO = RAIZ / "experiments/baseline/maestro" / "salida"
VC = RAIZ / "experiments/evaluation/people" / "salida"

MODALIDADES = {
    "audio": "audio",
    "video": "pose",
}  # Manifiesto -> nombre en modelos_locales_por_hogar.csv


def emd_clases(labels_h, pesos_h, labels_g, pesos_g):
    return float(wasserstein_distance(labels_h, labels_g, pesos_h, pesos_g))


def emd_por_hogar(modalidad_manifiesto):
    man = pd.read_csv(MAESTRO / f"manifiesto_{modalidad_manifiesto}.csv", keep_default_na=False)
    tr = man[man.split == "train"]
    glob = tr.etiqueta.value_counts().sort_index()
    glob_lab, glob_w = glob.index.to_numpy(), glob.to_numpy().astype(float)
    filas = []
    for h, g in tr.groupby("hogar"):
        c = g.etiqueta.value_counts().reindex([0, 1], fill_value=0)
        emd = emd_clases(c.index.to_numpy(), c.to_numpy().astype(float), glob_lab, glob_w)
        filas.append({"hogar": int(h), "n_train": len(g), "n_fight": int(c.get(1, 0)), "emd": emd})
    return pd.DataFrame(filas)


def main():
    loc = pd.read_csv(VC / "modelos_locales_por_hogar.csv")
    loc["hogar"] = loc.hogar.astype(int)
    resumen = []
    for mod_manifiesto, mod_local in MODALIDADES.items():
        emd = emd_por_hogar(mod_manifiesto)
        emd.to_csv(SALIDA / f"emd_por_hogar_{mod_manifiesto}.csv", index=False)

        ba_local = (
            loc[(loc.modalidad == mod_local) & (loc.test == "previa")]
            .groupby("hogar")
            .ba.mean()
            .rename("ba_local_media")
        )
        df = emd.set_index("hogar").join(ba_local).dropna()
        rho = spearmanr(df.emd, df.ba_local_media)
        resumen.append(
            {
                "modalidad": mod_local,
                "n_hogares": len(df),
                "spearman_emd_vs_ba_local": round(rho.statistic, 3),
                "p_valor": round(rho.pvalue, 4),
            }
        )
        df.to_csv(SALIDA / f"emd_vs_ba_local_{mod_local}.csv")

        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.scatter(df.emd, df.ba_local_media, s=60)
        for h, r in df.iterrows():
            ax.annotate(
                str(h),
                (r.emd, r.ba_local_media),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=7,
            )
        ax.set_xlabel("EMD del hogar (vs. pool global, dataset maestro)")
        ax.set_ylabel("BA del modelo local (media 5 pliegues, test previo)")
        ax.set_title(
            f"{mod_local}: ρ={rho.statistic:.2f} (p={rho.pvalue:.3f}, n={len(df)})", fontsize=10
        )
        fig.tight_layout()
        fig.savefig(SALIDA / "graficos" / f"emd_vs_ba_local_{mod_local}.png", dpi=150)
        plt.close(fig)

    tabla = pd.DataFrame(resumen)
    tabla.to_csv(SALIDA / "00_resumen_emd_maestro.csv", index=False)
    print(tabla.to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
