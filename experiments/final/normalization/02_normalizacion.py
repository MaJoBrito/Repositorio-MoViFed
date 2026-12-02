"""Entrena y evalúa el fisiológico 3A normalizado por persona y su fusión multimodal.

Las ventanas de línea base de prueba se excluyen de la evaluación. La etiqueta A y el protocolo
de entrenamiento permanecen separados de esa normalización.
"""

import json

import numpy as np
import pandas as pd
import torch

from movifed.modalities.physiological.normalization import normalizar
from experiments.final.normalization.comun_opt import (
    ALGS,
    D62,
    NOMBRE_ALG,
    OF6,
    S29,
    SALIDA,
    cargar,
    con_ic,
    episodios,
    funciones_metricas,
    fusionar,
    holm,
    logits_fisio,
    prob_fisio,
    prueba_pareada,
    umbral_optimo_ba,
    valores,
    ventanas_recolectada,
)

F01 = cargar("f01", D62 / "01_fisio_3A.py")
R12 = F01.R12
N_BASE = 3
NEUTRAL = 0
MET = (
    "AUC",
    "BA",
    "F1 violencia",
    "recall violencia",
    "recall no violencia",
    "precisión violencia",
    "precisión no violencia",
)


def entrenar(tabla, cols, etq):
    out = {}
    for c in S29.plan():
        n = c["nombre6"].split(" ")[0]
        if n not in OF6.values():
            continue
        hog, test, media, desvio, _, tt = F01.datos_entrenamiento(tabla, cols, etq, c)
        p, y, modelo, hist, _, info = F01.entrenar_hist(
            hog, test, media, desvio, c["algoritmo"], False, False
        )
        out[c["algoritmo"]] = (p, y, modelo, hist, info, tt)
    return out


def main():
    for s in ("probs", "modelos"):
        (SALIDA / s).mkdir(parents=True, exist_ok=True)
    ver = {}
    tabla0, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    tabla = tabla0[tabla0[etq].notna()]
    assert len(tabla) == len(tabla0)
    prueba = set(S29.M1.ACT_TEST)
    tn, base_p, info = normalizar(tabla, cols, prueba)
    info.to_csv(SALIDA / "norm_lineas_base.csv", index=False)
    sin_de = tn[cols].isna().any(axis=1)
    ver["filas_sin_DE_fuera_del_entrenamiento"] = {
        "n": int(sin_de.sum()),
        "actores": sorted(int(a) for a in tn[sin_de].actor_id),
    }
    assert not (sin_de & tn.actor_id.isin(prueba)).any()
    # La tabla sin normalizar debe reproducir la referencia previa.
    E0 = entrenar(tabla, cols, etq)
    for alg in ALGS:
        z = np.load(D62 / "salida" / "probs" / f"3A__{OF6[alg]}.npz")
        ver[f"control_sin_normalizar_{alg}_max_dif_con_62"] = float(
            np.abs(E0[alg][0] - z["probs"]).max()
        )
    assert all(ver[f"control_sin_normalizar_{a}_max_dif_con_62"] == 0 for a in ALGS), ver
    EN = entrenar(tn[~sin_de], cols, etq)
    tt = E0["fedavg"][5]
    y = E0["fedavg"][1]
    assert (EN["fedavg"][1] == y).all() and (EN["fedavg"][5].index == tt.index).all()
    G = (tt.actor_id.astype(int).astype(str) + "_" + tt.emotion_code.astype(str)).to_numpy()
    excl = base_p[tabla.index.get_indexer(tt.index)]
    iv, it = R12.dividir_val_test(len(y))
    sel, rep = iv[~excl[iv]], it[~excl[it]]
    ver.update(
        test_ventanas=len(y),
        ventanas_base_excluidas=int(excl.sum()),
        seleccion_n=len(sel),
        reportada_n=len(rep),
        reportada_positivos=int(y[rep].sum()),
        seleccion_positivos=int(y[sel].sum()),
    )
    corridas = []
    for alg in ALGS:
        p, _, modelo, hist, inf, _ = EN[alg]
        np.savez(SALIDA / "probs" / f"3A_norm__{OF6[alg]}.npz", probs=p, labels=y)
        torch.save(modelo.state_dict(), SALIDA / "modelos" / f"3A_norm__{OF6[alg]}.pt")
        corridas.append(
            {
                "algoritmo": NOMBRE_ALG[alg],
                "perdida_ronda_50": hist[-1]["perdida_local_media"],
                "perdida_ronda_1": hist[0]["perdida_local_media"],
                **inf,
            }
        )
    pd.DataFrame(corridas).to_csv(SALIDA / "norm_corridas.csv", index=False)
    # Fisiológico por ventana: umbral en selección, métricas en la reportada
    filas, adop, sis = [], {}, {}
    yr, gr = y[rep], G[rep]
    for alg in ALGS:
        for version, p in (("3A", E0[alg][0]), ("3A normalizado", EN[alg][0])):
            u, _ = R12.elegir_umbral(p[sel], y[sel])
            ba_sel = valores(y[sel], p[sel], u)["BA"]
            sis[(alg, version)] = (p[rep], u)
            filas.append(
                {
                    "algoritmo": NOMBRE_ALG[alg],
                    "version": version,
                    "umbral": u,
                    "BA seleccion": ba_sel,
                    "n": len(rep),
                    "positivos": int(yr.sum()),
                    "prevalencia": float(yr.mean()),
                    **con_ic(yr, gr, p[rep], u),
                }
            )
        a, b = filas[-2]["BA seleccion"], filas[-1]["BA seleccion"]
        adop[NOMBRE_ALG[alg]] = {
            "BA_seleccion_3A": a,
            "BA_seleccion_normalizado": b,
            "mejora": bool(b > a),
        }
    adop["regla"] = "se adopta solo si mejora la BA de la mitad de selección en los tres algoritmos"
    adop["adoptada"] = all(adop[NOMBRE_ALG[a]]["mejora"] for a in ALGS)
    met_f = pd.DataFrame(filas)
    met_f.to_csv(SALIDA / "norm_fisio_metricas.csv", index=False)
    R = []

    def comparar(fam, comp, y_, g_, a_, b_, principal):
        fa, fb = funciones_metricas(y_, *a_), funciones_metricas(y_, *b_)
        for m in MET:
            R.append(
                {
                    "familia": fam,
                    "comparacion": comp,
                    "metrica": m,
                    **prueba_pareada(y_, g_, fa[m], fb[m]),
                    "principal": principal and m in ("AUC", "BA"),
                }
            )

    for alg in ALGS:
        comparar(
            "N1. Fisiológico por ventana: normalizado vs 3A",
            f"{NOMBRE_ALG[alg]}",
            yr,
            gr,
            sis[(alg, "3A")],
            sis[(alg, "3A normalizado")],
            True,
        )
    # Fusión con el fisiológico normalizado
    W = ventanas_recolectada()
    val, test, yw, gw, vid, fn = W["val"], W["test"], W["y"], W["g"], W["video_origen"], W["fn"]
    assert (W["tabla"].index == tabla.index).all()
    X0, XN = tabla[cols].to_numpy(), tn[cols].to_numpy()
    usa_base = base_p[fn] & test
    usa_sin_de = sin_de.to_numpy()[fn]
    ver.update(
        fusion_test_ventanas=int(test.sum()),
        fusion_test_emparejadas_con_base_excluidas=int(usa_base.sum()),
        fusion_ventanas_emparejadas_con_fila_sin_DE=int(usa_sin_de.sum()),
    )
    assert not (usa_sin_de & test).any(), "una ventana de prueba usa la fila sin DE"
    val = (
        val & ~usa_sin_de
    )  # Esas ventanas de val quedan fuera del ajuste de la fusión, en las dos versiones
    ver["fusion_val_ventanas_usadas"] = int(val.sum())
    te = test & ~usa_base
    yt, gt = yw[te], gw[te]
    ffil, fsis = [], {}
    for alg in ALGS:
        p0 = prob_fisio(
            logits_fisio(D62 / "salida" / "modelos" / f"3A__{OF6[alg]}.pt", X0), fn, val, yw
        )
        pn = prob_fisio(
            logits_fisio(SALIDA / "modelos" / f"3A_norm__{OF6[alg]}.pt", np.nan_to_num(XN)),
            fn,
            val,
            yw,
        )
        for nombre, P, combo in (
            ("video + audio", np.column_stack([W["video"][alg], W["audio"][alg], p0]), (1, 1, 0)),
            (
                "video + audio + fisio 3A",
                np.column_stack([W["video"][alg], W["audio"][alg], p0]),
                (1, 1, 1),
            ),
            (
                "video + audio + fisio 3A normalizado",
                np.column_stack([W["video"][alg], W["audio"][alg], pn]),
                (1, 1, 1),
            ),
        ):
            p = fusionar(P, combo, val, yw)
            tau = umbral_optimo_ba(p[val], yw[val])
            sv, yv, _, _ = episodios(p, yw, vid, gw, val)
            se, ye, ge, _ = episodios(p, yw, vid, gw, te)
            tau_e = umbral_optimo_ba(sv, yv)
            fsis[(alg, nombre, "ventana")] = (p[te], tau)
            fsis[(alg, nombre, "episodio")] = (se, tau_e, ye, ge)
            for unidad, (yy, gg, pp, uu) in (
                ("ventana", (yt, gt, p[te], tau)),
                ("episodio (video de origen)", (ye, ge, se, tau_e)),
            ):
                ffil.append(
                    {
                        "algoritmo": NOMBRE_ALG[alg],
                        "sistema": nombre,
                        "unidad": unidad,
                        "tau": uu,
                        "n": len(yy),
                        "positivos": int(yy.sum()),
                        "prevalencia": float(yy.mean()),
                        **con_ic(yy, gg, pp, uu),
                    }
                )
    met_u = pd.DataFrame(ffil)
    met_u.to_csv(SALIDA / "norm_fusion_metricas.csv", index=False)
    for alg in ALGS:
        a_, b_ = (
            fsis[(alg, "video + audio + fisio 3A", "ventana")],
            fsis[(alg, "video + audio + fisio 3A normalizado", "ventana")],
        )
        comparar(
            "N2. Fusión por ventana: con fisio normalizado vs con 3A",
            NOMBRE_ALG[alg],
            yt,
            gt,
            a_,
            b_,
            True,
        )
        a_, b_ = (
            fsis[(alg, "video + audio + fisio 3A", "episodio")],
            fsis[(alg, "video + audio + fisio 3A normalizado", "episodio")],
        )
        assert (a_[2] == b_[2]).all()
        comparar(
            "N3. Fusión por episodio: con fisio normalizado vs con 3A",
            NOMBRE_ALG[alg],
            a_[2],
            a_[3],
            a_[:2],
            b_[:2],
            True,
        )
    pr = pd.DataFrame(R)
    pr["p_holm"] = np.nan
    for _, i in pr.groupby("familia").groups.items():
        pr.loc[i, "p_holm"] = holm(pr.loc[i, "p_valor"].to_numpy())
    pr["significativa"] = np.where(pr.p_holm < 0.05, "sí", "no")
    pr.to_csv(SALIDA / "norm_pruebas.csv", index=False)
    (SALIDA / "norm_adopcion.json").write_text(
        json.dumps(adop, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (SALIDA / "norm_verificacion.json").write_text(
        json.dumps(ver, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.set_option("display.width", 250)
    print(info.to_string(index=False))
    print(json.dumps(ver, indent=1, ensure_ascii=False))
    print(json.dumps(adop, indent=1, ensure_ascii=False))
    print(
        met_f[
            [
                "algoritmo",
                "version",
                "umbral",
                "BA seleccion",
                "n",
                "AUC",
                "BA",
                "F1 violencia",
                "recall violencia",
                "precisión violencia",
                "recall no violencia",
                "precisión no violencia",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        met_u[
            [
                "algoritmo",
                "sistema",
                "unidad",
                "tau",
                "n",
                "AUC",
                "BA",
                "recall violencia",
                "precisión violencia",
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


if __name__ == "__main__":
    main()
