"""Evalúa la fusión de audio, pose y fisiológico 3A en los audiovisuales recolectados.

La fisiología se empareja por clase y split, no por sincronización. Temperaturas, pesos y
umbrales se ajustan en validación.
"""

import json

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT, DATA_ROOT
from movifed.evaluation.statistics import (
    ALGS,
    NOMBRE_ALG,
    RAIZ,
    AQUI,
    auc,
    cargar,
    con_ic,
    funciones_metricas,
    holm,
    prueba_pareada,
    valores,
)
import movifed.modalities.video.esqueletos as E  # noqa: E402
import experiments.baseline.pose.paso5_evaluar as P5  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402

S29 = cargar("sim29", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py")
FED = S29.FED
SALIDA = AQUI / "salida"
MA = E.MA
VIDEO_OF = {
    "fedavg": "fedavg_sm20_R300",
    "fedprox": "fedprox_sm20_R300",
    "centralizado": "centralizado_sm20",
}
OF6 = {
    "centralizado": "fisio_K10_a100_t0_r0_centralizado_R50",
    "fedavg": "fisio_K10_a1_t0_r0_fedavg_R50",
    "fedprox": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
}


def emparejar(fus, asig, etiqueta_fila):
    """Asigna filas fisiológicas de la misma clase y split mediante permutaciones con reemplazo."""
    fus = fus.copy()
    fus["fila_fisio"] = -1
    asig = asig.assign(et=etiqueta_fila[asig.fila_fisio.to_numpy()])
    rngf = np.random.default_rng(MA.SEMILLA + 1)
    for (persona, split, etiqueta), g in fus.groupby(["persona_ref", "split", "etiqueta"]):
        splits_f = ["test"] if split == "test" else ["train", "val"]
        filas_f = asig[
            (asig.persona == persona) & asig.split.isin(splits_f) & (asig.et == etiqueta)
        ].fila_fisio.to_numpy()
        if len(filas_f) == 0:
            continue
        orden = []
        while len(orden) < len(g):
            orden.extend(rngf.permutation(filas_f))
        fus.loc[g.index, "fila_fisio"] = orden[: len(g)]
    return fus


def fusion(P, combo, val, y):
    """Pesos en val (ajustar_pesos sobre las columnas presentes) y probabilidad fusionada en todas las filas."""
    k = [i for i, c in enumerate(combo) if c]
    w = np.zeros(3)
    w[k] = FU.ajustar_pesos(P[val][:, k], y[val])
    return FU.fusionar(P, np.tile(combo, (len(P), 1)), "pesos", w), w


def main():
    FUS_REF = pd.read_csv(
        RAIZ / "experiments/baseline/pose" / "salida" / "resultados_fedprox" / "metricas_test.csv"
    )
    ver, params = {}, []
    disp = torch.device("cpu")
    fus0 = pd.read_csv(MA.SALIDA / "fusion_recolectada.csv")
    asig = pd.read_csv(
        RAIZ / "experiments/preprocessing/collected" / "salida" / "fisio_asignacion.csv"
    )
    fis = pd.read_csv(
        DATA_ROOT
        / "senales_fisiologicas/modelos_y_features"
        / "SEÑALES_FISIO"
        / "features_fisio.csv"
    )
    tabla, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    assert len(tabla) == len(fis) and (tabla.actor_id.values == fis.actor_id.values).all()
    yA = tabla[etq].to_numpy()
    assert not np.isnan(yA).any()
    yA = yA.astype(int)
    # Emparejamiento
    orig = emparejar(
        fus0.drop(columns="fila_fisio"), asig, fis.riesgo_bin_true.to_numpy().astype(int)
    )
    ver["reproduce_emparejamiento_de_10"] = bool(
        (orig.fila_fisio.to_numpy() == fus0.fila_fisio.to_numpy()).all()
    )
    nuevo = emparejar(fus0.drop(columns="fila_fisio"), asig, yA)
    val, test = (fus0.split == "val").to_numpy(), (fus0.split == "test").to_numpy()
    y = fus0.etiqueta.to_numpy().astype(int)
    g = fus0.grupo_evento.to_numpy().astype(str)
    fo, fn = fus0.fila_fisio.to_numpy(), nuevo.fila_fisio.to_numpy()
    res = {
        "ventanas": {"val": int(val.sum()), "test": int(test.sum())},
        "sin_fila_fisio_con_etiqueta_A": int((fn < 0).sum()),
    }
    for nom, m in (("val", val), ("test", test)):
        res[f"{nom}_filas_que_cambian"] = int((fo[m] != fn[m]).sum())
        res[f"{nom}_emparejamiento_anterior_con_clase_A_distinta"] = int((yA[fo[m]] != y[m]).sum())
        res[f"{nom}_repeticiones_anterior"] = int(pd.Series(fo[m]).duplicated().sum())
        res[f"{nom}_repeticiones_nuevo"] = int(pd.Series(fn[m]).duplicated().sum())
        res[f"{nom}_filas_distintas_nuevo"] = int(len(set(fn[m])))
        res[f"{nom}_uso_maximo_de_una_fila_nuevo"] = int(pd.Series(fn[m]).value_counts().max())
        res[f"{nom}_actores_fisio_nuevo"] = sorted(
            int(a) for a in set(fis.actor_id.to_numpy()[fn[m]])
        )
    res["clase_A_coincide_con_la_ventana"] = bool((yA[fn] == y).all())
    res["val_actores_son_de_entrenamiento_del_fisio"] = bool(
        not set(res["val_actores_fisio_nuevo"]) & {7, 11, 16, 18}
    )
    (SALIDA / "emparejamiento_resumen.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    nuevo[["clip_key", "split", "etiqueta", "grupo_evento", "persona_ref"]].assign(
        fila_fisio_anterior=fo, fila_fisio_3A=fn, actor_fisio_3A=fis.actor_id.to_numpy()[fn]
    ).to_csv(SALIDA / "emparejamiento.csv", index=False)
    # Audio y video anteriores (sin tocar)
    man_a = MA.cargar_manifiesto("audio")
    ev_a = man_a[(man_a.fuente == "recolectada") & man_a.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    va = (ev_a.split == "val").to_numpy()
    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man_v = MA.cargar_manifiesto("video")
    ev_v = man_v[(man_v.fuente == "recolectada") & man_v.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    vv = (ev_v.split == "val").to_numpy()
    filas_v = np.array([fila[("recolectada", c)] for c in ev_v.clave])
    audio, video = {}, {}
    for alg in ALGS:
        nom = P5.elegir_audio(alg)
        La = P5.logits_red("audio", P5.MOD_MAESTRO / f"{nom}.pt", ev_a, disp)
        Ta = FU.fit_temperature(La[va], ev_a.etiqueta.to_numpy()[va])
        audio[alg] = (
            fus0.clip_key.map(dict(zip(ev_a.clave, FU.sigmoid(La / Ta)))).to_numpy().astype(float)
        )
        params.append(
            {"algoritmo": NOMBRE_ALG[alg], "parametro": f"audio ({nom}) temperatura", "valor": Ta}
        )
    for stem in sorted(
        p.stem.replace("pose_", "") for p in (E.SALIDA / "modelos").glob("pose_*.pt")
    ):
        Lv = P5.logits_pose(f"pose_{stem}", X, disp)[filas_v]
        Tv = FU.fit_temperature(Lv[vv], ev_v.etiqueta.to_numpy()[vv])
        video[stem] = (
            fus0.clip_key.map(dict(zip(ev_v.clave, FU.sigmoid(Lv / Tv)))).to_numpy().astype(float)
        )
        params.append({"algoritmo": stem, "parametro": "video temperatura", "valor": Tv})
    # Se comparan la referencia fisiológica previa y el modelo 3A.
    Xf = torch.as_tensor(tabla[cols].to_numpy(), dtype=torch.float32)
    lf_ant = np.load(RAIZ / "experiments/multimodal/previous" / "logits" / "fedavg_a1.npz")[
        "fisio"
    ].astype(float)
    lf3 = {}
    for alg in ALGS:
        m = FED.crear_modelo("fisio", np.zeros(len(cols)), np.ones(len(cols)))
        m.load_state_dict(torch.load(SALIDA / "modelos" / f"3A__{OF6[alg]}.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            lf3[alg] = m(Xf).squeeze(1).numpy().astype(float)
        z = np.load(SALIDA / "probs" / f"3A__{OF6[alg]}.npz")
        te = np.isin(fis.actor_id.to_numpy(), [7, 11, 16, 18])
        ver[f"fisio_3A_{alg}_logits_reproducen_probs_01_max_dif"] = float(
            np.abs(FU.sigmoid(lf3[alg][te]) - z["probs"]).max()
        )

    def pf(logits, filas):
        L = logits[filas]
        T = FU.fit_temperature(L[val], y[val])
        return FU.sigmoid(L / T), float(T)

    pf_ant, T_ant = pf(lf_ant, fo)
    # Se comprueba la fusión de referencia antes de incorporar 3A.
    for alg in ALGS:
        s = VIDEO_OF[alg]
        P = np.column_stack([video[s], audio[alg], pf_ant])
        for entrada, combo in (("video+audio", (1, 1, 0)), ("video+audio+fisio", (1, 1, 1))):
            p, _ = fusion(P, combo, val, y)
            ref = FUS_REF[
                (FUS_REF.modelo == f"Esqueletos {s}") & (FUS_REF.entrada == entrada)
            ].auc.iloc[0]
            ver[f"anterior_{alg}_{entrada}_AUC_dif_con_11"] = float(
                abs(auc(y[test], p[test]) - ref)
            )
        ref_a = FUS_REF[FUS_REF.modelo == f"audio {P5.elegir_audio(alg)} (referencia)"].auc.iloc[0]
        ver[f"anterior_{alg}_audio_AUC_dif_con_11"] = float(
            abs(auc(y[test], audio[alg][test]) - ref_a)
        )
    ver["anterior_todo_reproduce_11_(<1e-3)"] = all(
        v < 1e-3 for k, v in ver.items() if k.endswith("_dif_con_11")
    )
    # Sistemas por algoritmo
    yt, gt = y[test], g[test]
    filas, sistemas = [], {}
    for alg in ALGS:
        s = VIDEO_OF[alg]
        p3, T3 = pf(lf3[alg], fn)
        p3f, T3f = pf(lf3["fedavg"], fn)
        params += [
            {"algoritmo": NOMBRE_ALG[alg], "parametro": "fisio 3A propio temperatura", "valor": T3},
            {
                "algoritmo": NOMBRE_ALG[alg],
                "parametro": "fisio 3A FedAvg temperatura",
                "valor": T3f,
            },
            {
                "algoritmo": NOMBRE_ALG[alg],
                "parametro": "fisio anterior (FedAvg) temperatura",
                "valor": T_ant,
            },
        ]
        cand = {
            "video": (np.column_stack([video[s], audio[alg], p3]), (1, 0, 0)),
            "audio": (np.column_stack([video[s], audio[alg], p3]), (0, 1, 0)),
            "fisiológico 3A": (np.column_stack([video[s], audio[alg], p3]), (0, 0, 1)),
            "video + audio": (np.column_stack([video[s], audio[alg], p3]), (1, 1, 0)),
            "video + audio + fisio 3A": (np.column_stack([video[s], audio[alg], p3]), (1, 1, 1)),
            "video + audio + fisio 3A FedAvg (referencia)": (
                np.column_stack([video[s], audio[alg], p3f]),
                (1, 1, 1),
            ),
            "video + audio + fisio anterior (capítulo)": (
                np.column_stack([video[s], audio[alg], pf_ant]),
                (1, 1, 1),
            ),
        }
        for nombre, (P, combo) in cand.items():
            p, w = fusion(P, combo, val, y)
            tau = umbral_optimo_ba(p[val], y[val])
            sistemas[(alg, nombre)] = (p[test], tau)
            v05 = valores(yt, p[test], 0.5)
            filas.append(
                {
                    "algoritmo": NOMBRE_ALG[alg],
                    "sistema": nombre,
                    "video": s,
                    "audio": P5.elegir_audio(alg),
                    "pesos": json.dumps([round(float(x), 4) for x in w]),
                    "tau": tau,
                    "n": int(test.sum()),
                    "positivos": int(yt.sum()),
                    "prevalencia": float(yt.mean()),
                    "BA con 0.5": v05["BA"],
                    **con_ic(yt, gt, p[test], tau),
                }
            )
            params.append(
                {
                    "algoritmo": NOMBRE_ALG[alg],
                    "parametro": f"{nombre}: pesos (video, audio, fisio)",
                    "valor": json.dumps([round(float(x), 4) for x in w]),
                }
            )
            params.append(
                {"algoritmo": NOMBRE_ALG[alg], "parametro": f"{nombre}: tau", "valor": tau}
            )
    met = pd.DataFrame(filas)
    met.to_csv(SALIDA / "fusion_metricas.csv", index=False)
    pd.DataFrame(params).to_csv(SALIDA / "fusion_parametros.csv", index=False)
    np.savez(
        SALIDA / "fusion_probs.npz",
        y=yt,
        grupo=gt,
        **{f"{a}__{n}": sistemas[(a, n)][0] for a, n in sistemas},
    )
    # Pruebas pareadas (mismas ventanas de test; grupo = evento)
    R = []
    MET = (
        "AUC",
        "BA",
        "F1 violencia",
        "recall violencia",
        "recall no violencia",
        "precisión violencia",
        "precisión no violencia",
    )

    def comparar(fam, comp, ka, kb, principal):
        (pa, ua), (pb, ub) = sistemas[ka], sistemas[kb]
        fa, fb = funciones_metricas(yt, pa, ua), funciones_metricas(yt, pb, ub)
        for m in MET:
            R.append(
                {
                    "familia": fam,
                    "comparacion": comp,
                    "metrica": m,
                    **prueba_pareada(yt, gt, fa[m], fb[m]),
                    "principal": principal and m in ("AUC", "BA"),
                }
            )

    for alg in ALGS:
        n = NOMBRE_ALG[alg]
        comparar(
            "A. Fusión con 3A frente a la fusión anterior",
            f"{n}: 3A vs anterior",
            (alg, "video + audio + fisio anterior (capítulo)"),
            (alg, "video + audio + fisio 3A"),
            True,
        )
        comparar(
            "B. Ganancia del fisiológico 3A",
            f"{n}: video + audio + fisio 3A vs video + audio",
            (alg, "video + audio"),
            (alg, "video + audio + fisio 3A"),
            True,
        )
        comparar(
            "C. Fisiológico propio frente a FedAvg en todas",
            f"{n}: 3A propio vs 3A FedAvg",
            (alg, "video + audio + fisio 3A FedAvg (referencia)"),
            (alg, "video + audio + fisio 3A"),
            False,
        )
    for a, b in (("centralizado", "fedavg"), ("fedavg", "fedprox"), ("centralizado", "fedprox")):
        comparar(
            "D. Algoritmos (video + audio + fisio 3A)",
            f"{NOMBRE_ALG[b]} vs {NOMBRE_ALG[a]}",
            (a, "video + audio + fisio 3A"),
            (b, "video + audio + fisio 3A"),
            (a, b) != ("centralizado", "fedprox"),
        )
    pr = pd.DataFrame(R)
    pr["p_holm"] = np.nan
    for _, i in pr.groupby("familia").groups.items():
        pr.loc[i, "p_holm"] = holm(pr.loc[i, "p_valor"].to_numpy())
    pr["significativa"] = np.where(pr.p_holm < 0.05, "sí", "no")
    pr.to_csv(SALIDA / "fusion_pruebas.csv", index=False)
    # Configuraciones de video: AUC y BA con 0.5 y con el umbral calibrado.
    conf = []
    for s, pv in video.items():
        alg = P5.algoritmo_de(s)
        for etiqueta_f, pfis in (("anterior", pf_ant), ("3A", pf(lf3[alg], fn)[0])):
            P = np.column_stack([pv, audio[alg], pfis])
            for entrada, combo in (("video+audio", (1, 1, 0)), ("video+audio+fisio", (1, 1, 1))):
                if entrada == "video+audio" and etiqueta_f == "3A":
                    continue
                p, w = fusion(P, combo, val, y)
                tau = umbral_optimo_ba(p[val], y[val])
                conf.append(
                    {
                        "video": f"Esqueletos {s}",
                        "algoritmo": NOMBRE_ALG[alg],
                        "entrada": entrada,
                        "fisiologico": etiqueta_f if combo[2] else "—",
                        "AUC": auc(yt, p[test]),
                        "BA con 0.5": valores(yt, p[test], 0.5)["BA"],
                        "tau": tau,
                        **{k: v for k, v in valores(yt, p[test], tau).items() if k != "AUC"},
                        "pesos": json.dumps([round(float(x), 4) for x in w]),
                    }
                )
    cf = pd.DataFrame(conf)
    ref = FUS_REF[FUS_REF.test == "recolectada"].set_index(["modelo", "entrada"]).auc
    an = cf[cf.fisiologico != "3A"]
    ver["configuraciones_anterior_AUC_max_dif_con_11"] = float(
        max(abs(r.AUC - ref.loc[(r.video, r.entrada)]) for r in an.itertuples())
    )
    cf.to_csv(SALIDA / "fusion_configuraciones.csv", index=False)
    (SALIDA / "verificaciones_fusion.json").write_text(
        json.dumps(ver, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.set_option("display.width", 260)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(ver, indent=1))
    print(
        met[
            [
                "algoritmo",
                "sistema",
                "pesos",
                "tau",
                "AUC",
                "BA con 0.5",
                "BA",
                "F1 violencia",
                "recall violencia",
                "recall no violencia",
                "precisión violencia",
                "precisión no violencia",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        pr[pr.principal][
            [
                "familia",
                "comparacion",
                "metrica",
                "A",
                "B",
                "diferencia",
                "ic95_inf",
                "ic95_sup",
                "p_holm",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        cf[["video", "entrada", "fisiologico", "AUC", "BA con 0.5", "tau", "BA"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
