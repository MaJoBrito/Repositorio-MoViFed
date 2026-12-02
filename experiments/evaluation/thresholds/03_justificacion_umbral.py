"""Calcula conteos, contrastes pareados y curvas de balanced accuracy para el umbral de decisión."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/thresholds"
RAIZ = ROOT
SALIDA = AQUI / "salida"
from movifed.fusion.fusion_tardia import ajustar_pesos, fusionar  # noqa: E402
from movifed.fusion.umbral_oficial import CANDIDATOS, curva_ba, decidir, umbral_optimo_ba  # noqa: E402

PRED = RAIZ / "experiments/evaluation/people" / "salida" / "predicciones_recolectadas.csv"
N_BOOT, SEMILLA = 2000, 20260926


def conteos(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return tp, fn, tn, fp


def metricas(y, pred):
    tp, fn, tn, fp = conteos(y, pred)
    r1 = tp / (tp + fn) if tp + fn else np.nan
    r0 = tn / (tn + fp) if tn + fp else np.nan
    return {
        "ba": (r1 + r0) / 2,
        "recall_violencia": r1,
        "recall_no_violencia": r0,
        "precision_alertas": tp / (tp + fp) if tp + fp else np.nan,
        "tasa_alertas": float(pred.mean()),
    }


def predicciones_por_pliegue(pred, modalidad, alg):
    """Probabilidades, etiquetas, validación y grupos por pliegue para la fusión pose/audio."""
    for k in sorted(pred.pliegue.unique()):
        sel = (pred.pliegue == k) & (pred.algoritmo == alg)
        if modalidad != "pose+audio":
            d = pred[sel & (pred.modalidad == modalidad)]
            if d.empty:
                continue
            yield (
                k,
                d.p.to_numpy(),
                d.y.to_numpy().astype(int),
                (d.split == "val").to_numpy(),
                d.grupo_evento.to_numpy(),
            )
            continue
        a = pred[sel & (pred.modalidad == "audio")].set_index("clave")
        p = pred[sel & (pred.modalidad == "pose")].set_index("clave")
        if a.empty or p.empty:
            continue
        j = p.join(a[["p"]], rsuffix="_audio", how="inner")
        probs = np.column_stack([j.p, j.p_audio, np.full(len(j), np.nan)])
        y, val = j.y.to_numpy().astype(int), (j.split == "val").to_numpy()
        w = np.r_[ajustar_pesos(probs[val][:, :2], y[val]), 0.0]
        pf = fusionar(probs, np.tile([1.0, 1.0, 0.0], (len(j), 1)), "pesos", w)
        yield k, pf, y, val, j.grupo_evento.to_numpy()


def bootstrap_dif(y, pred_a, pred_b, grupos, rng):
    """IC 95 % de metricas(pred_a) − metricas(pred_b), remuestreando grupos de evento."""
    ug = np.unique(grupos)
    idx_g = {g: np.flatnonzero(grupos == g) for g in ug}
    difs = {m: [] for m in ("ba", "recall_violencia", "recall_no_violencia")}
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_g[g] for g in rng.choice(ug, len(ug), replace=True)])
        ma, mb = metricas(y[idx], pred_a[idx]), metricas(y[idx], pred_b[idx])
        for m in difs:
            difs[m].append(ma[m] - mb[m])
    return {m: tuple(np.nanpercentile(v, [2.5, 97.5])) for m, v in difs.items()}


# 1. Justificación
def justificacion():
    pred = pd.read_csv(PRED)
    rng = np.random.default_rng(SEMILLA)
    filas, curva = [], None
    for modalidad in ("pose", "audio", "pose+audio"):
        for alg in ("fedavg", "fedprox", "centralizado"):
            partes, taus = [], []
            for k, p, y, val, g in predicciones_por_pliegue(pred, modalidad, alg):
                tau = umbral_optimo_ba(p[val], y[val])  # Regla oficial: solo val
                tau_oraculo = umbral_optimo_ba(p[~val], y[~val])  # NO válido: cota de referencia
                taus.append(tau)
                partes.append(
                    pd.DataFrame(
                        {
                            "p": p[~val],
                            "y": y[~val],
                            "g": g[~val],
                            "tau": tau,
                            "tau_oraculo": tau_oraculo,
                        }
                    )
                )
            if not partes:
                continue
            t = pd.concat(partes, ignore_index=True)
            p, y, g = t.p.to_numpy(), t.y.to_numpy(), t.g.to_numpy()
            pred05, pred_of, pred_or = (
                decidir(p, 0.5),
                (p > t.tau.to_numpy()).astype(int),
                (p > t.tau_oraculo.to_numpy()).astype(int),
            )
            m05, mof, mor = metricas(y, pred05), metricas(y, pred_of), metricas(y, pred_or)
            ic = bootstrap_dif(y, pred_of, pred05, g, rng)
            filas.append(
                {
                    "modalidad": modalidad,
                    "algoritmo": alg,
                    "n_test": len(t),
                    "prevalencia_violencia": y.mean(),
                    "auc": roc_auc_score(y, p),
                    "auc_igual_con_cualquier_umbral": True,  # Roc_auc_score no recibe umbral
                    "tau_val_min": min(taus),
                    "tau_val_max": max(taus),
                    "tau_val_mediana": float(np.median(taus)),
                    **{f"{m}_0.5": v for m, v in m05.items()},
                    **{f"{m}_oficial": v for m, v in mof.items()},
                    **{f"{m}_oraculo_test": v for m, v in mor.items()},
                    "brecha_ba_oficial_vs_oraculo": mor["ba"] - mof["ba"],
                    **{f"dif_{m}_ic95_inf": lo for m, (lo, hi) in ic.items()},
                    **{f"dif_{m}_ic95_sup": hi for m, (lo, hi) in ic.items()},
                }
            )
            if modalidad == "pose+audio" and alg == "fedavg":
                curva = (p, y, t.tau.median(), t.tau_oraculo.median())
    return pd.DataFrame(filas), curva


def figura(curva):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, y, tau_med, tau_or = curva
    ba = curva_ba(p, y)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(CANDIDATOS, ba, color="#3b6ea5", lw=2, label="BA en test según el umbral")
    for x, nombre, estilo in (
        (0.5, "0.5 (convencional)", ":"),
        (tau_med, f"oficial, elegido en val (mediana {tau_med:.3f})", "-"),
        (tau_or, f"elegido en test, no válido (mediana {tau_or:.3f})", "--"),
    ):
        ax.axvline(x, ls=estilo, color="#444", lw=1.2, label=nombre)
    ax.set_xlabel("Umbral τ")
    ax.set_ylabel("Balanced Accuracy (test)")
    ax.set_title("Fusión pose+audio, FedAvg, personas nuevas (5 pliegues)")
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SALIDA / "curva_ba_umbral_pose_audio.png", dpi=150)
    plt.close(fig)


# 2. Auditoría
def auditoria():
    filas = []

    def agrega(origen, caso, ba05, baof, r05, rof, umbral):
        filas.append(
            {
                "origen": origen,
                "caso": caso,
                "umbral_oficial": umbral,
                "ba_0.5": ba05,
                "ba_oficial": baof,
                "dif_ba": baof - ba05,
                "recall_violencia_0.5": r05,
                "recall_violencia_oficial": rof,
                "dif_recall_violencia": rof - r05,
            }
        )

    d = pd.read_csv(
        RAIZ / "experiments/evaluation/metrics" / "salida" / "10_umbral_optimo_oficiales.csv"
    )
    for (mod, fuente), gr in d.groupby(["modelo", "fuente"], sort=False):
        a, b = gr[gr.umbral == 0.5].iloc[0], gr[gr.umbral != 0.5]
        b = b.iloc[0] if not b.empty else a
        agrega(
            "experiments/evaluation/metrics/10_ modelos oficiales",
            f"{mod} · {fuente}",
            a.ba,
            b.ba,
            a.recall_clase1,
            b.recall_clase1,
            b.umbral,
        )
    d = pd.read_csv(
        RAIZ
        / "experiments/evaluation/metrics"
        / "salida"
        / "12_recalibracion_umbral_client_drift.csv"
    )
    for r in d.itertuples():
        agrega(
            "experiments/evaluation/metrics/12_ client drift (audio)",
            f"{r.modalidad} {r.algoritmo} α={r.alfa:g}",
            r._9,
            r.test_ba_con_umbral,
            r._10,
            r.test_recall1_con_umbral,
            r.umbral_elegido_en_val,
        )
    d = pd.read_csv(
        RAIZ / "experiments/disconnections" / "salida" / "recalibracion_umbral_caida.csv"
    )
    for r in d.to_dict("records"):
        agrega(
            "experiments/disconnections/03_ caída intermitente",
            f"{r['modalidad']} α={r['alfa']:g}",
            r["caida_test_ba_0.5"],
            r["caida_test_ba_con_umbral"],
            r["caida_test_recall1_0.5"],
            r["caida_test_recall1_con_umbral"],
            r["umbral_elegido_en_val"],
        )
    for archivo, origen in (
        ("fisio_oficial_umbral.csv", "20. A fisiológico oficial"),
        ("fisio_maestro_umbral.csv", "20. B fisiológico maestro"),
        ("umbral_fusion_pose_audio.csv", "experiments/evaluation/thresholds/02_ fusión pose+audio"),
    ):
        f = SALIDA / archivo
        if not f.exists():
            continue
        d = pd.read_csv(f)
        clave_cal = "calibrado" if "calibrado" in set(d.tipo_umbral) else "optimo_val"
        rec = "recall_clase1" if "recall_clase1" in d.columns else "recall_violencia"
        for alg, gr in d.groupby("algoritmo", sort=False):
            a, b = gr[gr.tipo_umbral == "0.5"].iloc[0], gr[gr.tipo_umbral == clave_cal].iloc[0]
            agrega(origen, alg, a.ba, b.ba, a[rec], b[rec], b.get("umbral", np.nan))
    f = RAIZ / "experiments/federated/pose" / "salida" / "resumen_pose.csv"
    if f.exists():
        # Varios escenarios de hogares incompletos reutilizan la misma corrida (`corrida_usada`): se cuenta una vez
        d = pd.read_csv(f).drop_duplicates(["corrida_usada", "fuente", "tipo_umbral"])
        for (corrida, fuente), gr in d.groupby(["corrida_usada", "fuente"], sort=False):
            a, b = gr[gr.tipo_umbral == "0.5"], gr[gr.tipo_umbral == "calibrado"]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            agrega(
                f"19. simulación PoseTCN · {fuente}",
                corrida,
                a.ba,
                b.ba,
                a.recall_clase1,
                b.recall_clase1,
                b.umbral,
            )
    return pd.DataFrame(filas)


def main():
    SALIDA.mkdir(exist_ok=True)
    j, curva = justificacion()
    j.to_csv(SALIDA / "justificacion_umbral.csv", index=False)
    if curva is not None:
        figura(curva)
    a = auditoria()
    a.to_csv(SALIDA / "auditoria_regla_oficial.csv", index=False)

    pd.set_option("display.width", 220)
    cols = [
        "modalidad",
        "algoritmo",
        "prevalencia_violencia",
        "tasa_alertas_0.5",
        "tasa_alertas_oficial",
        "auc",
        "ba_0.5",
        "ba_oficial",
        "ba_oraculo_test",
        "dif_ba_ic95_inf",
        "dif_ba_ic95_sup",
        "recall_violencia_0.5",
        "recall_violencia_oficial",
        "dif_recall_violencia_ic95_inf",
        "dif_recall_violencia_ic95_sup",
        "tau_val_min",
        "tau_val_max",
    ]
    print(
        "1. JUSTIFICACIÓN (test de personas nuevas, 12.)\n"
        + j[cols].round(3).to_string(index=False)
    )
    print("\n2. AUDITORÍA por origen (diferencia de BA y recall de violencia, oficial − 0.5)")
    res = a.groupby("origen", sort=False).agg(
        casos=("dif_ba", "size"),
        ba_sube=("dif_ba", lambda s: int((s > 0.0005).sum())),
        ba_igual=("dif_ba", lambda s: int((s.abs() <= 0.0005).sum())),
        ba_baja=("dif_ba", lambda s: int((s < -0.0005).sum())),
        dif_ba_media=("dif_ba", "mean"),
        dif_ba_min=("dif_ba", "min"),
        dif_recall_media=("dif_recall_violencia", "mean"),
    )
    print(res.round(3).to_string())
    print(
        f"\nTotal: {len(a)} casos; BA sube en {(a.dif_ba > 0.0005).sum()}, igual en {(a.dif_ba.abs() <= 0.0005).sum()}, "
        f"baja en {(a.dif_ba < -0.0005).sum()} (peor caída {a.dif_ba.min():.3f})."
    )
    print(
        "Casos donde la BA baja:\n"
        + a[a.dif_ba < -0.0005][
            [
                "origen",
                "caso",
                "umbral_oficial",
                "ba_0.5",
                "ba_oficial",
                "recall_violencia_0.5",
                "recall_violencia_oficial",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
