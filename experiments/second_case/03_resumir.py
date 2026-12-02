"""Genera tablas y figuras del metamodelo evidencial desde las predicciones guardadas."""

import argparse
import json

import numpy as np
import pandas as pd

import experiments.second_case.comun as CM

PCOLS = [f"p{k}" for k in range(len(CM.GRUPOS))]
REFERENCIA = {
    "audio": 0.8877,
    "audio+fisiologico+video": 0.8930,
}  # Referencia LOSO del sistema externo.
ORDEN = ["centralizado", "fedavg", "fedprox", "fedavg_ejemplos", "local"]


def metricas_grupo(g):
    return pd.Series(CM.metricas(g[PCOLS].to_numpy(), g.emocion.values))


def f1(g):
    return CM.metricas(g[PCOLS].to_numpy(), g.emocion.values)["F1_macro_5grupos"]


def f1_rapido(yg, pred, n=len(CM.GRUPOS)):
    """F1 macro sobre los 5 grupos = f1_score(average="macro", labels=range(5), zero_division=0), en numpy
    (el bootstrap llama esto miles de veces)."""
    cm = np.bincount(yg * n + pred, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    a = ap.parse_args()
    base = CM.SALIDA / "prueba" if a.prueba else CM.SALIDA
    pred_dir, corr_dir, res_dir = base / "predicciones", base / "corridas", base / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)
    corridas = {
        r.stem: pd.read_csv(
            r, dtype={"participante": str, "participante_prueba": str, "hogar_local": str}
        )
        for r in sorted(pred_dir.glob("*.csv"))
    }
    if not corridas:
        raise SystemExit(f"No hay predicciones en {pred_dir}: corre primero 02_experimentos.py")

    filas = []
    for nombre, d in corridas.items():
        metodo, K = d.metodo.iloc[0], int(d.K.iloc[0])
        for comb, g in d.groupby("combinacion"):
            if metodo == "local":
                por_hogar = pd.DataFrame(
                    [
                        CM.metricas(h[PCOLS].to_numpy(), h.emocion.values)
                        for _, h in g.groupby("hogar_local")
                        if len(h) >= 10
                    ]
                )
                if por_hogar.empty:
                    continue
                m = {
                    k: por_hogar[k].mean()
                    for k in ("F1_macro_5grupos", "bal_acc_5grupos", "logloss_grupos")
                }
                m.update(
                    n=int(len(g)),
                    F1_DE_entre_hogares=por_hogar.F1_macro_5grupos.std(),
                    hogares=len(por_hogar),
                )
            else:
                m = CM.metricas(g[PCOLS].to_numpy(), g.emocion.values)
            filas.append(
                {
                    "corrida": nombre,
                    "metodo": metodo,
                    "K": "—" if metodo == "centralizado" else K,
                    "combinacion": comb,
                    **m,
                }
            )
    tab = pd.DataFrame(filas)
    tab["orden"] = tab.metodo.map({m: i for i, m in enumerate(ORDEN)})
    tab = tab.sort_values(["orden", "K", "corrida", "combinacion"]).drop(columns="orden")
    tab.to_csv(res_dir / "tabla_fusion.csv", index=False)

    cen = tab[tab.metodo == "centralizado"].set_index("combinacion")
    for comb, ref in REFERENCIA.items():
        if comb in cen.index and not a.prueba:
            v = cen.loc[comb, "F1_macro_5grupos"]
            print(
                f"Comprobación centralizado {comb}: {v:.4f} (referencia {ref:.4f}) "
                f"{'OK' if abs(v - ref) < 5e-4 else 'NO COINCIDE'}"
            )

    brecha = []
    if "centralizado" in corridas:
        c = corridas["centralizado"].set_index(["combinacion", "fila"])
        rng = np.random.default_rng(CM.SEMILLA)
        for nombre, d in corridas.items():
            if d.metodo.iloc[0] in ("centralizado", "local"):
                continue
            for comb, g in d.groupby("combinacion"):
                g = g.set_index(["combinacion", "fila"])
                ref = c.loc[g.index]
                yg = np.array([CM.COD_G[e] for e in g.emocion.values])
                pf, pc = g[PCOLS].to_numpy().argmax(1), ref[PCOLS].to_numpy().argmax(1)
                parts = g.participante.values
                unicos = np.unique(parts)
                por_part = {p: np.where(parts == p)[0] for p in unicos}
                f_fed, f_cen = f1_rapido(yg, pf), f1_rapido(yg, pc)
                reps = []
                for _ in range(2000):
                    ix = np.concatenate([por_part[p] for p in rng.choice(unicos, len(unicos))])
                    reps.append(f1_rapido(yg[ix], pf[ix]) - f1_rapido(yg[ix], pc[ix]))
                lo, hi = np.percentile(reps, [2.5, 97.5])
                brecha.append(
                    {
                        "corrida": nombre,
                        "combinacion": comb,
                        "n": len(g),
                        "F1_federado": f_fed,
                        "F1_centralizado": f_cen,
                        "delta_F1": f_fed - f_cen,
                        "IC95_inf": lo,
                        "IC95_sup": hi,
                    }
                )
    brecha = pd.DataFrame(brecha)
    brecha.to_csv(res_dir / "brecha_vs_centralizado.csv", index=False)

    conv = []
    for r in sorted(corr_dir.glob("*.json")):
        j = json.loads(r.read_text(encoding="utf-8"))
        for p in j["pliegues"]:
            for h in p.get("historial", []):
                conv.append(
                    {"corrida": r.stem, "participante_prueba": p["participante_prueba"], **h}
                )
    conv = pd.DataFrame(conv)
    if len(conv):
        conv = (
            conv.groupby(["corrida", "ronda"])[["perdida_local", "perdida_prueba"]]
            .mean()
            .reset_index()
        )
        conv.to_csv(res_dir / "convergencia.csv", index=False)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
            for nombre, g in conv.groupby("corrida"):
                for ax, col in zip(ejes, ("perdida_local", "perdida_prueba")):
                    ax.plot(g.ronda, g[col], label=nombre, lw=1.6)
            if "centralizado" in corridas:
                d = corridas["centralizado"]
                d = d[d.combinacion == "disponibles"]
                ll = CM.metricas(d[PCOLS].to_numpy(), d.emocion.values)["logloss_grupos"]
                ejes[1].axhline(ll, color="k", ls="--", lw=1, label="centralizado")
            ejes[0].set_title("Pérdida local media (tras el entrenamiento local)")
            ejes[1].set_title("Log-loss en la participante de prueba")
            for ax in ejes:
                ax.set_xlabel("Ronda")
                ax.grid(alpha=0.3)
            ejes[1].legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(res_dir / "fig_convergencia.png", dpi=150)
        except Exception as e:  # la figura es opcional
            print("Figura omitida:", e)

    clave = ["audio", "video", "fisiologico", "audio+fisiologico+video", "disponibles"]
    pv = tab[tab.combinacion.isin(clave)].pivot_table(
        index="corrida", columns="combinacion", values="F1_macro_5grupos", sort=False
    )
    pv = pv[[c for c in clave if c in pv.columns]]
    lin = [
        "## F1 macro (5 grupos), LOSO 15 participantes",
        "",
        "| Corrida | " + " | ".join(pv.columns) + " |",
        "|" + "---|" * (1 + len(pv.columns)),
    ]
    lin += [f"| {i} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for i, r in pv.iterrows()]
    if len(brecha):
        b = brecha[brecha.combinacion.isin(["audio+fisiologico+video", "disponibles"])]
        lin += [
            "",
            "## Brecha federado − centralizado (Δ F1, IC 95 % por participantes)",
            "",
            "| Corrida | Combinación | Δ F1 | IC 95 % |",
            "|---|---|---|---|",
        ]
        lin += [
            f"| {r.corrida} | {r.combinacion} | {r.delta_F1:+.3f} | {r.IC95_inf:+.3f} a {r.IC95_sup:+.3f} |"
            for r in b.itertuples()
        ]
    (res_dir / "tablas.md").write_text("\n".join(lin), encoding="utf-8")
    print("\n".join(lin))
    print(f"\nGuardado en {res_dir}")


if __name__ == "__main__":
    main()
