"""Calcula diferencias pareadas por pliegue a partir de las predicciones guardadas."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/people"
import movifed.fusion.fusion as FU  # noqa: E402

S = AQUI / "salida"
N_BOOT, SEMILLA = 2000, 20260926


def main():
    pred = pd.read_csv(S / "predicciones_recolectadas.csv")
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for alg in ("fedavg", "fedprox", "centralizado"):
        bloques = []
        for k in sorted(pred.pliegue.unique()):
            a = pred[
                (pred.pliegue == k) & (pred.modalidad == "audio") & (pred.algoritmo == alg)
            ].set_index("clave")
            p = pred[
                (pred.pliegue == k) & (pred.modalidad == "pose") & (pred.algoritmo == alg)
            ].set_index("clave")
            j = p.join(a[["p"]], rsuffix="_audio", how="inner")
            Pm = np.column_stack([j.p, j.p_audio, np.full(len(j), np.nan)])
            v = (j.split == "val").to_numpy()
            w = np.r_[FU.ajustar_pesos(Pm[v][:, :2], j.y.to_numpy()[v]), 0.0]
            pf = FU.fusionar(Pm, np.tile([1.0, 1.0, 0.0], (len(j), 1)), "pesos", w)
            bloques.append(
                pd.DataFrame(
                    {
                        "pliegue": k,
                        "y": j.y.to_numpy()[~v],
                        "audio": j.p_audio.to_numpy()[~v],
                        "pose": j.p.to_numpy()[~v],
                        "fusion": pf[~v],
                        "grupo": j.grupo_evento.to_numpy()[~v],
                    }
                )
            )
        d = pd.concat(bloques, ignore_index=True)
        grupos = d.grupo.unique()
        idx = {g: np.flatnonzero(d.grupo.to_numpy() == g) for g in grupos}
        difs = []
        for _ in range(N_BOOT):
            s = np.concatenate([idx[g] for g in rng.choice(grupos, len(grupos))])
            if d.y.to_numpy()[s].min() == d.y.to_numpy()[s].max():
                continue
            difs.append(
                roc_auc_score(d.y.to_numpy()[s], d.fusion.to_numpy()[s])
                - roc_auc_score(d.y.to_numpy()[s], d.audio.to_numpy()[s])
            )
        difs = np.array(difs)
        por_pl = d.groupby("pliegue").apply(
            lambda g: roc_auc_score(g.y, g.fusion) - roc_auc_score(g.y, g.audio)
        )
        filas.append(
            {
                "algoritmo": alg,
                "auc_audio": roc_auc_score(d.y, d.audio),
                "auc_fusion": roc_auc_score(d.y, d.fusion),
                "ganancia": roc_auc_score(d.y, d.fusion) - roc_auc_score(d.y, d.audio),
                "ganancia_ic95": np.percentile(difs, [2.5, 97.5]).round(3).tolist(),
                "prob_ganancia_positiva": float((difs > 0).mean()),
                "pliegues_con_ganancia": f"{int((por_pl > 0).sum())} de {len(por_pl)}",
            }
        )
    gan = pd.DataFrame(filas)
    gan.to_csv(S / "ganancia_multimodal_pareada.csv", index=False)

    # Global agregado frente a locales, por pliegue (test recolectado y previo)
    pp = pd.read_csv(S / "metricas_por_pliegue.csv")
    loc = pd.read_csv(S / "modelos_locales_por_hogar.csv")
    comp = []
    for (k, mod, alg, test), g in loc.groupby(["pliegue", "modalidad", "algoritmo", "test"]):
        glob = pp[
            (pp.pliegue == k) & (pp.modalidad == mod) & (pp.algoritmo == alg) & (pp.test == test)
        ].auc
        comp.append(
            {
                "pliegue": k,
                "modalidad": mod,
                "algoritmo": alg,
                "test": test,
                "auc_global": float(glob.iloc[0]),
                "auc_local_media": g.auc.mean(),
                "auc_local_mejor": g.auc.max(),
                "hogares_locales_mejores_que_global": int((g.auc > glob.iloc[0]).sum()),
                "hogares": len(g),
            }
        )
    comp = pd.DataFrame(comp)
    comp.to_csv(S / "global_frente_a_locales.csv", index=False)
    res = comp.groupby(["modalidad", "algoritmo", "test"]).agg(
        auc_global=("auc_global", "mean"),
        auc_local_media=("auc_local_media", "mean"),
        locales_mejores=("hogares_locales_mejores_que_global", "sum"),
        total=("hogares", "sum"),
    )
    res["ganancia_agregacion"] = res.auc_global - res.auc_local_media

    pd.set_option("display.width", 220)
    print(
        "Ganancia multimodal pareada (pose+audio frente a audio solo, test recolectado agrupado):"
    )
    print(gan.round(3).to_string(index=False))
    print("\nModelo global agregado frente a modelos locales (media de los 5 pliegues):")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
