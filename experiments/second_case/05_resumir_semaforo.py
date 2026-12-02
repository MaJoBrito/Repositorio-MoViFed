"""Resume las predicciones y los contrastes del semáforo de riesgo."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from movifed.paths import ROOT

AQUI = ROOT / "experiments/second_case"
import movifed.second_case.external.config as C  # noqa: E402
from movifed.second_case.external.metamodelo.umbrales import ece  # noqa: E402

SEMILLA = 20260926
REFERENCIA_ELLOS = {
    "audio+fisiologico+video": 0.97,
    "fisiologico+video": 0.88,
    "fisiologico": 0.70,
}
CLAVE = [
    "audio",
    "video",
    "fisiologico",
    "fisiologico+video",
    "audio+fisiologico+video",
    "disponibles",
]
ORDEN = ["centralizado", "semfed", "e2e", "local"]


def auc(y, s):
    """AUC por rangos (= roc_auc_score), rápido para el bootstrap."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def costo(alto, nivel):
    return (
        C.COSTO_FN * (alto & (nivel == 0))
        + C.COSTO_FP * (~alto & (nivel == 2))
        + C.COSTO_DUDA * (nivel == 1)
    )


def metricas(g):
    alto, nv = (g.riesgo == 2).to_numpy(), g.nivel.to_numpy()
    return {
        "n": len(g),
        "AUC_riesgo_alto": auc(alto, g.q),
        "ECE": ece(g.q, alto),
        "pct_verde": np.mean(nv == 0),
        "pct_amarillo": np.mean(nv == 1),
        "pct_rojo": np.mean(nv == 2),
        "sensibilidad_rojo": np.mean(nv[alto] == 2) if alto.any() else np.nan,
        "falso_verde": np.mean(nv[alto] == 0) if alto.any() else np.nan,
        "precision_rojo": np.mean(alto[nv == 2]) if (nv == 2).any() else np.nan,
        "costo_medio": float(costo(alto, nv).mean()),
    }


def familia(nombre):
    return next(f for f in ORDEN if nombre.startswith(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    a = ap.parse_args()
    base = AQUI / "salida" / ("prueba/semaforo" if a.prueba else "semaforo")
    res_dir = base / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)
    corridas = {
        r.stem: pd.read_csv(
            r, dtype={"participante": str, "participante_prueba": str, "hogar_local": str}
        )
        for r in sorted((base / "predicciones").glob("*.csv"))
    }
    if not corridas:
        raise SystemExit(
            f"No hay predicciones en {base / 'predicciones'}: corre primero 04_semaforo.py"
        )

    filas = []
    for nombre, d in corridas.items():
        for comb, g in d.groupby("combinacion"):
            if familia(nombre) == "local":
                ph = pd.DataFrame(
                    [
                        metricas(h)
                        for _, h in g.groupby("hogar_local")
                        if len(h) >= 10 and (h.riesgo == 2).nunique() == 2
                    ]
                )
                if ph.empty:
                    continue
                m = ph.mean().to_dict()
                m.update(
                    n=len(g),
                    AUC_DE_entre_hogares=ph.AUC_riesgo_alto.std(),
                    costo_DE_entre_hogares=ph.costo_medio.std(),
                    hogares=len(ph),
                )
            else:
                m = metricas(g)
            filas.append(
                {
                    "corrida": nombre,
                    "familia": familia(nombre),
                    "K": int(d.K.iloc[0]),
                    "combinacion": comb,
                    **m,
                }
            )
    tab = pd.DataFrame(filas)
    tab["o"] = tab.familia.map({f: i for i, f in enumerate(ORDEN)})
    tab = tab.sort_values(["o", "corrida", "combinacion"]).drop(columns="o")
    tab.to_csv(res_dir / "tabla_semaforo.csv", index=False)

    brecha = []
    if "centralizado" in corridas:
        c = corridas["centralizado"].set_index(["combinacion", "fila"])
        rng = np.random.default_rng(SEMILLA)
        for nombre, d in corridas.items():
            if familia(nombre) in ("centralizado", "local"):
                continue
            for comb, g in d.groupby("combinacion"):
                g = g.set_index(["combinacion", "fila"])
                ref = c.loc[g.index]
                alto = (g.riesgo == 2).to_numpy()
                qf, qc = g.q.to_numpy(), ref.q.to_numpy()
                cf, cc = costo(alto, g.nivel.to_numpy()), costo(alto, ref.nivel.to_numpy())
                parts = g.participante.to_numpy()
                unicos = np.unique(parts)
                por_part = {p: np.where(parts == p)[0] for p in unicos}
                reps_auc, reps_costo = [], []
                for _ in range(2000):
                    ix = np.concatenate([por_part[p] for p in rng.choice(unicos, len(unicos))])
                    reps_auc.append(auc(alto[ix], qf[ix]) - auc(alto[ix], qc[ix]))
                    reps_costo.append(cf[ix].mean() - cc[ix].mean())
                brecha.append(
                    {
                        "corrida": nombre,
                        "combinacion": comb,
                        "n": len(g),
                        "AUC": auc(alto, qf),
                        "AUC_centralizado": auc(alto, qc),
                        "delta_AUC": auc(alto, qf) - auc(alto, qc),
                        "IC95_AUC_inf": np.nanpercentile(reps_auc, 2.5),
                        "IC95_AUC_sup": np.nanpercentile(reps_auc, 97.5),
                        "costo": cf.mean(),
                        "costo_centralizado": cc.mean(),
                        "delta_costo": cf.mean() - cc.mean(),
                        "IC95_costo_inf": np.percentile(reps_costo, 2.5),
                        "IC95_costo_sup": np.percentile(reps_costo, 97.5),
                        "acuerdo_nivel": float(np.mean(g.nivel.to_numpy() == ref.nivel.to_numpy())),
                    }
                )
    brecha = pd.DataFrame(brecha)
    brecha.to_csv(res_dir / "brecha_semaforo.csv", index=False)

    conv, exact, msgs, trafico = [], [], {}, []
    for r in sorted((base / "corridas").glob("*.json")):
        j = json.loads(r.read_text(encoding="utf-8"))
        msgs.update(j.get("bytes_por_mensaje_flower", {}))
        for p in j["pliegues"]:
            if "bytes_total" in p:  # mensajes reales de Flower, sumados sobre los hogares
                n_h = len(p["hogares"])
                trafico.append(
                    {
                        "corrida": r.stem,
                        "subida_por_hogar_detector_kB": p["bytes_detector_principal"]["subida"]
                        / n_h
                        / 1e3,
                        "subida_por_hogar_total_kB": p["bytes_total"]["subida"] / n_h / 1e3,
                        "bajada_por_hogar_total_kB": p["bytes_total"]["bajada"] / n_h / 1e3,
                    }
                )
            if "historial_objetivo" not in p:
                continue
            exact.append(
                {
                    "corrida": r.stem,
                    "max_dif_cov_lw": p["max_dif_cov_lw"],
                    "max_dif_media_lw": p["max_dif_media_lw"],
                    "dif_contraccion": abs(p["contraccion_lw"] - p["contraccion_lw_juntos"]),
                    "max_dif_beta": float(
                        np.max(np.abs(np.subtract(p["beta"], p["beta_optimo_juntos"])))
                    ),
                    "rondas_logistica": len(p["historial_objetivo"]),
                }
            )
            for ronda, f in enumerate(p["historial_objetivo"], 1):
                conv.append(
                    {
                        "corrida": r.stem,
                        "ronda": ronda,
                        "brecha_relativa": (f - p["objetivo_optimo"]) / p["objetivo_optimo"],
                    }
                )
    exact = pd.DataFrame(exact)
    conv = pd.DataFrame(conv)
    if len(conv):
        conv = conv.groupby(["corrida", "ronda"]).brecha_relativa.mean().reset_index()
        conv.to_csv(res_dir / "convergencia_logistica.csv", index=False)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Solo el semáforo federado sobre el metamodelo centralizado (e2e da las mismas curvas). Color = K
            # (FedAvg); Newton en tinta oscura: es exacto y da la misma curva con cualquier K.
            color_k = {15: "#2a78d6", 5: "#eb6834", 3: "#1baf7a"}
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            piso = 1e-9
            for K, col in color_k.items():
                g = conv[conv.corrida == f"semfed_K{K}_fedavg"]
                if len(g):
                    ax.semilogy(
                        g.ronda,
                        g.brecha_relativa.clip(lower=piso),
                        color=col,
                        lw=2,
                        label=f"FedAvg, K = {K}",
                    )
                    ax.annotate(
                        f"FedAvg K = {K}",
                        (g.ronda.iloc[-1], g.brecha_relativa.iloc[-1]),
                        xytext=(6, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=8.5,
                        color="#3d3d3a",
                    )
            g = conv[conv.corrida == "semfed_K15"]
            if len(g):
                ax.semilogy(
                    g.ronda,
                    g.brecha_relativa.clip(lower=piso),
                    color="#3d3d3a",
                    lw=2,
                    ls="--",
                    marker="o",
                    ms=4,
                    label="Newton federado (cualquier K)",
                )
                ax.annotate(
                    "Newton federado\n(igual con K = 15, 5 y 3)",
                    (g.ronda.iloc[-1], piso),
                    xytext=(8, 4),
                    textcoords="offset points",
                    va="bottom",
                    fontsize=8.5,
                    color="#3d3d3a",
                )
            ax.set_xlim(0, conv.ronda.max() + 9)
            ax.set_xlabel("Ronda", color="#3d3d3a")
            ax.set_ylabel("(objetivo − óptimo) / óptimo", color="#3d3d3a")
            ax.set_title(
                "Logística del detector de riesgo: brecha con el óptimo centralizado\n"
                "media de 15 pliegues LOSO; el piso 10⁻⁹ marca convergencia numérica",
                fontsize=10,
                loc="left",
                color="#1f1f1d",
            )
            ax.grid(color="#e4e3dd", lw=0.6, which="major")
            ax.tick_params(colors="#5b5a55", labelsize=8.5)
            ax.legend(fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(0.9, 0.22))
            plt.tight_layout()
            plt.savefig(res_dir / "fig_convergencia_logistica.png", dpi=150)
        except Exception as e:  # la figura es opcional
            print("Figura omitida:", e)

    lin = ["## AUC de riesgo alto (LOSO, 15 participantes)", ""]
    pv = tab[tab.combinacion.isin(CLAVE)].pivot_table(
        index="corrida", columns="combinacion", values="AUC_riesgo_alto", sort=False
    )
    pv = pv[[c for c in CLAVE if c in pv.columns]]
    lin += ["| Corrida | " + " | ".join(pv.columns) + " |", "|" + "---|" * (1 + len(pv.columns))]
    lin += [f"| {i} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for i, r in pv.iterrows()]
    lin += [
        "| *su LEEME* | "
        + " | ".join(
            f"{REFERENCIA_ELLOS[c]:.2f}" if c in REFERENCIA_ELLOS else "—" for c in pv.columns
        )
        + " |"
    ]
    disp = tab[tab.combinacion == "disponibles"]
    lin += [
        "",
        "## Semáforo en el caso real (cada ventana con todas sus modalidades)",
        "",
        "| Corrida | Verde | Amarillo | Rojo | Sensib. rojo | Falso verde | Precisión rojo | ECE | Costo medio |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lin += [
        f"| {r.corrida} | {r.pct_verde:.1%} | {r.pct_amarillo:.1%} | {r.pct_rojo:.1%} | {r.sensibilidad_rojo:.3f} | "
        f"{r.falso_verde:.3f} | {r.precision_rojo:.3f} | {r.ECE:.3f} | {r.costo_medio:.3f}"
        + (f" ± {r.costo_DE_entre_hogares:.3f}" if r.familia == "local" else "")
        + " |"
        for r in disp.itertuples()
    ]
    if len(brecha):
        b = brecha[brecha.combinacion.isin(["audio+fisiologico+video", "disponibles"])]
        lin += [
            "",
            "## Brecha frente al centralizado (pareada, IC 95 % por participantes)",
            "",
            "| Corrida | Combinación | Δ AUC | IC 95 % | Δ costo | IC 95 % | Mismo nivel |",
            "|---|---|---|---|---|---|---|",
        ]
        lin += [
            f"| {r.corrida} | {r.combinacion} | {r.delta_AUC:+.3f} | {r.IC95_AUC_inf:+.3f} a {r.IC95_AUC_sup:+.3f} | "
            f"{r.delta_costo:+.3f} | {r.IC95_costo_inf:+.3f} a {r.IC95_costo_sup:+.3f} | {r.acuerdo_nivel:.1%} |"
            for r in b.itertuples()
        ]
    if len(exact):
        e = exact.groupby("corrida").max()
        lin += [
            "",
            "## Exactitud de las piezas federadas (máximo sobre los pliegues)",
            "",
            "| Corrida | Ledoit-Wolf: máx. Δ covarianza | Δ media | Δ contracción | Logística: máx. Δ β frente al óptimo | Rondas (máx.) |",
            "|---|---|---|---|---|---|",
        ]
        lin += [
            f"| {i} | {r.max_dif_cov_lw:.1e} | {r.max_dif_media_lw:.1e} | {r.dif_contraccion:.1e} | {r.max_dif_beta:.1e} | "
            f"{int(r.rondas_logistica)} |"
            for i, r in e.iterrows()
        ]
    if len(conv):
        ult = conv[conv.ronda == conv.ronda.max()].set_index("corrida").brecha_relativa
        lin += [
            "",
            "Brecha relativa del objetivo logístico en la última ronda: "
            + ", ".join(f"{k} {v:.1e}" for k, v in ult.items()),
        ]
    if msgs:
        lin += [
            "",
            "## Comunicación (mensajes reales de Flower, Parameters serializados)",
            "",
            "| Fase | Bajada (servidor → hogar) | Subida (hogar → servidor) |",
            "|---|---|---|",
        ]
        lin += [f"| {k} | {v['bajada']} B | {v['subida']} B |" for k, v in msgs.items()]
    if trafico:
        tr = pd.DataFrame(trafico).groupby("corrida").mean()
        tr.to_csv(res_dir / "trafico_semaforo.csv")
        lin += [
            "",
            "Por hogar y pliegue (media): subida del detector principal / subida total (incluye los K detectores "
            "sin cada hogar y Platt) / bajada total, en kB",
            "",
            "| Corrida | Subida detector | Subida total | Bajada total |",
            "|---|---|---|---|",
        ]
        lin += [
            f"| {i} | {r.subida_por_hogar_detector_kB:.1f} | {r.subida_por_hogar_total_kB:.1f} | {r.bajada_por_hogar_total_kB:.1f} |"
            for i, r in tr.iterrows()
        ]
    (res_dir / "tablas_semaforo.md").write_text("\n".join(lin), encoding="utf-8")
    print("\n".join(lin))
    print(f"\nGuardado en {res_dir}")


if __name__ == "__main__":
    main()
