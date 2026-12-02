"""Resume desempeño, convergencia y heterogeneidad de las corridas federadas."""

import json

import matplotlib

from movifed.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402

AQUI = ROOT / "experiments/resource_profiling/device"
RAIZ = ROOT
RES = RAIZ / "experiments/federated/audio_fisio" / "resultados"
MAN = RAIZ / "experiments/preprocessing/homes" / "manifiestos"
SALIDA = AQUI / "resultados"
MODS = [
    "fisio",
    "audio_xdv",
]  # El video vigente (PoseTCN) se simula en experiments/federated/pose
TITULO = {"fisio": "Fisiológico", "audio_xdv": "Audio (audio_xdv)", "video": "Video"}


AZUL, NARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, MUTED, GRILLA, FONDO = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
SERIE = {100.0: (AZUL, "o", "-"), 1.0: (NARANJA, "s", "-"), 0.5: (AQUA, "^", "-")}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TINTA2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlecolor": TINTA,
        "figure.facecolor": FONDO,
        "axes.facecolor": FONDO,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRILLA,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def cargar():
    filas, curvas = [], {}
    for f in sorted(RES.glob("*_R50.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        if c["modalidad"] not in MODS:
            continue
        z = np.load(f.with_name(f.stem + "_probs_test.npz"))
        p, y = z["probs"], z["labels"]
        ev = [h for h in r["historial"] if "auc_roc" in h]
        u = ev[-1]
        filas.append(
            dict(
                corrida=f.stem,
                modalidad=c["modalidad"],
                K=c["K"],
                alfa=c["alfa"],
                tasa=c["tasa"],
                rep=c["rep"],
                algoritmo=c["algoritmo"],
                mu=c["mu"] if c["algoritmo"] == "fedprox" else None,
                hogares=len(r["hogares_participantes"]),
                final_accuracy=accuracy_score(y, (p > 0.5).astype(int)),
                BA=u["balanced_accuracy"],
                F1=u["f1"],
                AUC=u["auc_roc"],
                perdida_local_final=r["historial"][-1]["perdida_local_media"],
            )
        )
        curvas[f.stem] = r["historial"]
    return pd.DataFrame(filas), curvas


def emd_particiones():
    e = pd.concat(
        [
            pd.read_csv(MAN / "resumen_particiones.csv"),
            pd.read_csv(MAN / "resumen_particiones_audio_xdv.csv"),
        ]
    )
    e = e[
        e.modalidad.isin(MODS + ["video"])
    ].copy()  # EMD de las particiones utilizadas por la simulación PoseTCN.
    e["alfa"] = pd.to_numeric(e.alfa, errors="coerce").fillna(
        1.0
    )  # Fisio: reparto por sujeto -> alfa=1 en las corridas
    return (
        e.groupby(["modalidad", "K", "alfa"])
        .agg(EMD_medio=("emd", "mean"), EMD_max=("emd", "max"))
        .reset_index()
    )


def nombre(mod, K, alfa, algo, mu=0.01):
    m = f"_mu{mu:g}" if algo == "fedprox" else ""
    return f"{mod}_K{K}_a{alfa:g}_t0_r0_{algo}{m}_R50"


def figura_convergencia(curvas, campo, ylabel, archivo):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    for ax, mod in zip(axes, MODS):
        alfas = [1.0] if mod == "fisio" else [100.0, 1.0, 0.5]
        for alfa in alfas:
            h = curvas[nombre(mod, 10, alfa, "fedavg")]
            pts = [(x["ronda"], x[campo]) for x in h if campo in x]
            col, mk, ls = SERIE[alfa]
            etiqueta = "FedAvg" if mod == "fisio" else f"FedAvg α={alfa:g}"
            ax.plot(
                *zip(*pts),
                color=col,
                lw=2,
                ls=ls,
                marker=mk,
                ms=4 if mod != "video" else 6,
                markevery=1 if mod == "video" else 5,
                label=etiqueta,
            )
        if campo == "auc_roc":  # Referencia: línea base centralizada (mismos datos)
            hc = [x for x in curvas[nombre(mod, 10, 100.0, "centralizado")] if campo in x]
            ax.axhline(
                hc[-1][campo],
                color=MUTED,
                lw=1.5,
                ls="--",
                label=f"Centralizado ({hc[-1][campo]:.3f})",
            )
        ax.set_title(TITULO[mod], loc="left", fontweight="bold")
        ax.set_xlabel("Ronda de comunicación")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 51)
        ax.legend(
            fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2
        )  # Fuera del área de datos
    fig.savefig(SALIDA / archivo, dpi=180)
    plt.close(fig)


def figura_emd(t, emd):
    d = t[(t.tasa == 0) & (t.algoritmo == "fedavg")].merge(emd, on=["modalidad", "K", "alfa"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    filas = []
    for ax, mod in zip(axes, MODS):
        g = d[d.modalidad == mod].sort_values("EMD_medio")
        rho = spearmanr(g.EMD_medio, g.AUC).statistic if len(g) > 2 else float("nan")
        filas.append(dict(modalidad=mod, puntos=len(g), spearman_EMD_vs_AUC=rho))
        for _, r in g.iterrows():
            col, mk, _ = SERIE.get(r.alfa, (AZUL, "o", "-"))
            ax.scatter(
                r.EMD_medio,
                r.AUC,
                s=70,
                color=col,
                marker=mk,
                edgecolor=FONDO,
                linewidth=2,
                zorder=3,
            )
            txt = f"K={r.K}" if mod == "fisio" else f"K={r.K}, α={r.alfa:g}"
            ax.annotate(
                txt,
                (r.EMD_medio, r.AUC),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
                color=TINTA2,
            )
        ax.set_title(TITULO[mod], loc="left", fontweight="bold")
        ax.text(
            0.98,
            0.97,
            f"Spearman ρ = {rho:.2f}  (n = {len(g)})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color=TINTA2,
        )
        ax.set_xlabel("EMD medio de la partición (hogar vs. global)")
        ax.set_ylabel("AUC final (FedAvg)")
        ax.margins(x=0.25, y=0.25)
    fig.savefig(SALIDA / "emd_vs_auc.png", dpi=180)
    plt.close(fig)
    return pd.DataFrame(filas), d


def main():
    SALIDA.mkdir(exist_ok=True)
    t, curvas = cargar()
    t.to_csv(SALIDA / "metricas_globales_por_corrida.csv", index=False)
    emd = emd_particiones()
    emd.to_csv(SALIDA / "emd_por_particion.csv", index=False)
    figura_convergencia(
        curvas, "auc_roc", "AUC-ROC del modelo global (test)", "convergencia_auc.png"
    )
    figura_convergencia(
        curvas, "perdida_local_media", "Pérdida local media (BCE)", "curva_perdida.png"
    )
    corr, d = figura_emd(t, emd)
    corr.to_csv(SALIDA / "correlacion_emd_auc.csv", index=False)

    pd.set_option("display.width", 200)
    b1 = t[(t.K == 10) & (t.tasa == 0) & ((t.mu.isna()) | (t.mu == 0.01))]
    print("Final Accuracy y demás métricas -- bloque 1 (K=10, hogares completos)")
    print(
        b1[["modalidad", "algoritmo", "alfa", "final_accuracy", "BA", "F1", "AUC"]]
        .sort_values(["modalidad", "algoritmo", "alfa"])
        .round(3)
        .to_string(index=False)
    )
    print("\nEMD medio por partición vs AUC final (FedAvg, hogares completos)")
    print(
        d[["modalidad", "K", "alfa", "EMD_medio", "EMD_max", "AUC"]]
        .sort_values(["modalidad", "EMD_medio"])
        .round(3)
        .to_string(index=False)
    )
    print("\n" + corr.round(2).to_string(index=False))
    # Ronda en la que el modelo alcanza el 95 % de su AUC final (velocidad de convergencia)
    conv = []
    for _, r in b1[b1.algoritmo != "centralizado"].iterrows():
        h = [x for x in curvas[r.corrida] if "auc_roc" in x]
        meta = 0.95 * h[-1]["auc_roc"]
        conv.append(
            dict(
                modalidad=r.modalidad,
                algoritmo=r.algoritmo,
                alfa=r.alfa,
                ronda_95pct_AUC_final=next(x["ronda"] for x in h if x["auc_roc"] >= meta),
            )
        )
    conv = pd.DataFrame(conv)
    conv.to_csv(SALIDA / "convergencia_ronda95.csv", index=False)
    print("\nRonda en que se alcanza el 95 % del AUC final\n" + conv.to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
