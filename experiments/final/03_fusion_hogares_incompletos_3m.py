"""Evalúa la fusión de tres modalidades cuando parte de los hogares carece de un sensor."""

import json

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT
from movifed.evaluation.statistics import AQUI, RAIZ, cargar

H24 = cargar("h24", ROOT / "experiments/missing_modalities/fusion_hogares_incompletos.py")
S29 = cargar("sim29", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py")
FED = S29.FED
from movifed.fusion.fusion_tardia import ajustar_pesos, fusionar  # noqa: E402
from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402

SALIDA = AQUI / "salida"
FU9 = cargar("fu9", ROOT / "movifed/fusion/fusion.py")
SEMILLA = 20260926
OF6 = {
    "centralizado": "fisio_K10_a100_t0_r0_centralizado_R50",
    "fedavg": "fisio_K10_a1_t0_r0_fedavg_R50",
    "fedprox": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
}
MODOS = {"azar": None, "pierde_video": 0, "pierde_audio": 1, "pierde_fisio": 2}


def main():
    asign = json.loads((H24.D12 / "pliegues.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(H24.D12 / "predicciones_recolectadas.csv")
    hogares, _ = H24.hogar_de_test(asign)
    bloques24, params24 = H24.preparar(pred, hogares)
    vf = pd.read_csv(H24.VENTANAS).drop_duplicates("clip_key").set_index("clip_key")
    asig = pd.read_csv(
        RAIZ / "experiments/preprocessing/collected" / "salida" / "fisio_asignacion.csv"
    )
    tabla, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    yA = tabla[etq].to_numpy().astype(int)
    asig["yA"] = yA[asig.fila_fisio.to_numpy()]
    Xf = torch.as_tensor(tabla[cols].to_numpy(), dtype=torch.float32)
    lf = {}
    for alg, n in OF6.items():
        m = FED.crear_modelo("fisio", np.zeros(len(cols)), np.ones(len(cols)))
        m.load_state_dict(torch.load(SALIDA / "modelos" / f"3A__{n}.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            lf[alg] = m(Xf).squeeze(1).numpy().astype(float)
    bloques, params, emp, ver = {}, [], [], []
    for k in range(H24.N_PLIEGUES):
        # El orden del pliegue sigue la unión de pose y audio por clave.
        sel = (pred.pliegue == k) & (pred.algoritmo == "fedavg")
        j = (
            pred[sel & (pred.modalidad == "pose")]
            .set_index("clave")
            .join(
                pred[sel & (pred.modalidad == "audio")].set_index("clave")[["p"]],
                rsuffix="_audio",
                how="inner",
            )
        )
        d = pd.DataFrame(
            {"clave": j.index, "split": j.split.to_numpy(), "y": j.y.to_numpy().astype(int)}
        )
        d["persona"] = vf.persona.reindex(d.clave).to_numpy()
        assert d.persona.notna().all()
        d["fila_fisio"] = -1
        rng = np.random.default_rng([SEMILLA + 1, k])
        for (persona, split, et), g in d.groupby(["persona", "split", "y"]):
            sp = ["test"] if split == "test" else ["train", "val"]
            f = asig[
                (asig.persona == persona) & asig.split.isin(sp) & (asig.yA == et)
            ].fila_fisio.to_numpy()
            if len(f) == 0:
                continue
            orden = []
            while len(orden) < len(g):
                orden.extend(rng.permutation(f))
            d.loc[g.index, "fila_fisio"] = orden[: len(g)]
        assert (d.fila_fisio >= 0).all(), f"pliegue {k}: ventanas sin fila fisiológica de su clase"
        assert (yA[d.fila_fisio] == d.y).all()
        emp.append(d.assign(pliegue=k, actor=tabla.actor_id.to_numpy()[d.fila_fisio]))
        val = (d.split == "val").to_numpy()
        for alg in H24.ALGORITMOS:
            b24 = bloques24[(alg, k)]
            selA = (pred.pliegue == k) & (pred.algoritmo == alg)
            jj = (
                pred[selA & (pred.modalidad == "pose")]
                .set_index("clave")
                .join(
                    pred[selA & (pred.modalidad == "audio")].set_index("clave")[["p"]],
                    rsuffix="_audio",
                    how="inner",
                )
            )
            assert (jj.index == j.index).all()
            L = lf[alg][d.fila_fisio.to_numpy()]
            T = FU9.fit_temperature(L[val], d.y.to_numpy()[val])
            P = np.column_stack([jj.p.to_numpy(), jj.p_audio.to_numpy(), 1 / (1 + np.exp(-L / T))])
            y = d.y.to_numpy()
            w = ajustar_pesos(P[val], y[val])
            pv = fusionar(P[val], np.ones((val.sum(), 3)), "pesos", w)
            tau = umbral_optimo_ba(pv, y[val])
            t = ~val
            taus = {
                c: umbral_optimo_ba(P[val, i], y[val])
                for i, c in enumerate(("pose", "audio", "fisio"))
            }
            assert np.allclose(P[t][:, :2], b24["probs"][:, :2]) and (y[t] == b24["y"]).all()
            bloques[(alg, k)] = {
                "probs": P[t],
                "y": y[t],
                "w": w,
                "tau": tau,
                "hogar": b24["hogar"],
                "taus": taus,
                "w24": b24["w"],
                "tau24": b24["tau"],
            }
            params.append(
                {
                    "algoritmo": alg,
                    "pliegue": k,
                    "temperatura_fisio": T,
                    "peso_video": w[0],
                    "peso_audio": w[1],
                    "peso_fisio": w[2],
                    "umbral_fusion_3m": tau,
                    **{f"umbral_{c}": v for c, v in taus.items()},
                    "umbral_fusion_24": b24["tau"],
                    "n_test": int(t.sum()),
                }
            )
    pd.concat(emp).to_csv(SALIDA / "hi3m_emparejamiento.csv", index=False)
    pd.DataFrame(params).to_csv(SALIDA / "hi3m_parametros_por_pliegue.csv", index=False)
    hog_k = {
        k: np.array(sorted(set(bloques[("fedavg", k)]["hogar"]))) for k in range(H24.N_PLIEGUES)
    }

    def agrupar(alg, f):
        P, Y, T = [], [], []
        for k in range(H24.N_PLIEGUES):
            p, tau = f(bloques[(alg, k)])
            P.append(p)
            Y.append(bloques[(alg, k)]["y"])
            T.append(np.full(len(p), tau))
        return np.concatenate(P), np.concatenate(Y), np.concatenate(T)

    # Se comprueban primero las referencias con hogares completos.
    r24 = pd.read_csv(
        RAIZ
        / "experiments/missing_modalities"
        / "salida"
        / "resumen_fusion_hogares_incompletos.csv"
    )
    ref = []
    for alg in H24.ALGORITMOS:
        P, Y, T = agrupar(
            alg,
            lambda b: (
                fusionar(
                    np.c_[b["probs"][:, :2], np.full(len(b["y"]), np.nan)],
                    np.tile([1.0, 1.0, 0.0], (len(b["y"]), 1)),
                    "pesos",
                    b["w24"],
                ),
                b["tau24"],
            ),
        )
        m = H24.metricas(P, Y, T)
        ref.append({"algoritmo": alg, "sistema": "pose + audio (24.)", **m})
        rr = r24[(r24.modo == "azar") & (r24.algoritmo == alg) & (r24.proporcion == 0)].iloc[0]
        ver.append(
            {
                "chequeo": f"{alg}: pose + audio con 0 % = 24.",
                "ok": bool(np.isclose(m["auc"], rr.auc_media) and np.isclose(m["ba"], rr.ba_media)),
            }
        )
        P, Y, T = agrupar(
            alg,
            lambda b: (fusionar(b["probs"], np.ones((len(b["y"]), 3)), "pesos", b["w"]), b["tau"]),
        )
        ref.append(
            {"algoritmo": alg, "sistema": "pose + audio + fisio 3A", **H24.metricas(P, Y, T)}
        )
        for i, c in enumerate(("pose", "audio", "fisio")):
            P, Y, T = agrupar(alg, lambda b, i=i, c=c: (b["probs"][:, i], b["taus"][c]))
            ref.append({"algoritmo": alg, "sistema": f"{c} solo", **H24.metricas(P, Y, T)})
    ref = pd.DataFrame(ref)
    ref.to_csv(SALIDA / "hi3m_referencias.csv", index=False)
    # Sorteos
    filas, sorteos = [], []
    for s in H24.SEMILLAS:
        for prop in H24.PROPORCIONES:
            sorteo = {}
            for k in range(H24.N_PLIEGUES):
                rng = np.random.default_rng([H24.SEMILLA_BASE, s, k, prop])
                n = int(np.floor(prop / 100 * len(hog_k[k]) + 0.5))
                eleg = rng.choice(hog_k[k], size=n, replace=False)
                sorteo[k] = dict(zip(eleg.tolist(), rng.integers(0, 3, size=n).tolist()))
                sorteos += [
                    {
                        "semilla": s,
                        "proporcion": prop,
                        "pliegue": k,
                        "hogar": h,
                        "pierde": ("video", "audio", "fisio")[c],
                    }
                    for h, c in sorteo[k].items()
                ]
            for alg in H24.ALGORITMOS:
                for modo, fija in MODOS.items():
                    P, Y, T, afect = [], [], [], 0
                    for k in range(H24.N_PLIEGUES):
                        b = bloques[(alg, k)]
                        m = np.ones((len(b["y"]), 3))
                        for h, c in sorteo[k].items():
                            q = b["hogar"] == h
                            m[q, c if fija is None else fija] = 0.0
                            afect += int(q.sum())
                        P.append(fusionar(b["probs"], m, "pesos", b["w"]))
                        Y.append(b["y"])
                        T.append(np.full(len(b["y"]), b["tau"]))
                    P, Y, T = np.concatenate(P), np.concatenate(Y), np.concatenate(T)
                    filas.append(
                        {
                            "algoritmo": alg,
                            "proporcion": prop,
                            "modo": modo,
                            "semilla": s,
                            "hogares_incompletos": sum(len(x) for x in sorteo.values()),
                            **H24.metricas(P, Y, T),
                            "ventanas_afectadas": afect / len(Y),
                        }
                    )
    ps = pd.DataFrame(filas)
    ps.to_csv(SALIDA / "hi3m_metricas_por_semilla.csv", index=False)
    pd.DataFrame(sorteos).to_csv(SALIDA / "hi3m_sorteos.csv", index=False)
    cols_m = list(H24.METRICAS) + ["ventanas_afectadas"]
    res = ps.groupby(["modo", "algoritmo", "proporcion"], sort=False)[cols_m].agg(["mean", "std"])
    res.columns = [f"{a}_{'media' if b == 'mean' else 'de'}" for a, b in res.columns]
    res = res.reset_index()
    mejor = ref[ref.sistema.str.endswith("solo")].groupby("algoritmo")[["auc", "ba"]].max()
    res = res.merge(
        mejor.rename(columns={"auc": "mejor_auc_solo", "ba": "mejor_ba_solo"}), on="algoritmo"
    )
    res["fusion_bajo_mejor_auc_solo"] = res.auc_media < res.mejor_auc_solo
    res.to_csv(SALIDA / "hi3m_resumen.csv", index=False)
    v = pd.DataFrame(ver)
    v.to_csv(SALIDA / "hi3m_verificacion.csv", index=False)
    pd.set_option("display.width", 250)
    print(v.to_string(index=False))
    print(ref.round(3).to_string(index=False))
    print(
        res[res.modo == "azar"][
            [
                "algoritmo",
                "proporcion",
                "auc_media",
                "auc_de",
                "ba_media",
                "recall_violencia_media",
                "precision_violencia_media",
                "ventanas_afectadas_media",
                "fusion_bajo_mejor_auc_solo",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        res[(res.modo != "azar") & (res.proporcion == 80)][
            ["modo", "algoritmo", "auc_media", "ba_media"]
        ]
        .round(3)
        .to_string(index=False)
    )
    if not v.ok.all():
        raise SystemExit("FALLA LA VERIFICACIÓN")


if __name__ == "__main__":
    main()
