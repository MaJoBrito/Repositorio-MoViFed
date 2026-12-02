"""Evalúa hogares incompletos, desconexiones y modelos locales/globales con el fisiológico 3A
normalizado.
"""

import json
import random

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import ConcatDataset

from movifed.paths import ROOT
from experiments.final.normalization.comun_opt import (
    ALGS,
    NOMBRE_ALG,
    OF6,
    S29,
    SALIDA,
    auc,
    cargar,
    funciones_metricas,
    holm,
    prueba_pareada,
    valores,
)

N = cargar("normalizacion_esc", ROOT / "experiments/final/normalization/02_normalizacion.py")
F01, R12 = N.F01, N.R12
FED = S29.FED
CAIDA = "fisio_K10_a1_pcaer0.1_pvolver0.3_fedavg_R50_s20260926"
BASE10 = "fisio_K10_a1_t0_r0_fedavg_R50"


def entrenar_hist(hog, test, media, desvio, algoritmo, caida, locales, ev):
    """Entrena con el orden del motor fisiológico; ev contiene los índices de test evaluados."""
    random.seed(S29.SEMILLA)
    np.random.seed(S29.SEMILLA)
    torch.manual_seed(S29.SEMILLA)
    rng = random.Random(S29.SEMILLA)
    disp = torch.device("cpu")
    tam = {int(h): len(ds) for h, ds in hog.items()}
    if algoritmo == "centralizado":
        hog = {0: ConcatDataset(list(hog.values()))}
    nombres = sorted(hog)
    patron = S29.patron_markov(nombres, rng) if caida else None
    clientes = {h: FED.ClienteHogar(h, hog[h], "fisio", disp, media, desvio) for h in nombres}
    modelo = FED.crear_modelo("fisio", media, desvio).to(disp)
    params = FED.obtener_parametros(modelo)
    cfg = {"epocas_locales": 1, "mu": S29.MU if algoritmo == "fedprox" else 0.0}
    hist, sin_part, ult = [], 0, {}
    for ronda in range(S29.RONDAS):
        participan = [h for h in nombres if patron is None or patron[h][ronda]]
        perd = []
        if participan:
            res = []
            for h in participan:
                p, n, met = clientes[h].fit(params, cfg)
                res.append((p, n))
                perd.append(met["loss"])
                if ronda == S29.RONDAS - 1:
                    ult[h] = p
            params = FED.aggregate(res)
            FED.cargar_parametros(modelo, params)
        else:
            sin_part += 1
        _, p_test, y_test = FED.evaluar(modelo, test, disp, FED.LOTE["fisio"])
        pt, yt = np.asarray(p_test), np.asarray(y_test).astype(int)
        hist.append(
            {
                "ronda": ronda + 1,
                "perdida_local_media": float(np.mean(perd)) if perd else np.nan,
                "auc_test_sin_base": float(auc(yt[ev], pt[ev])),
                "participan": len(participan),
            }
        )
    loc = {}
    if locales:
        for h, p in ult.items():
            m = FED.crear_modelo("fisio", media, desvio).to(disp)
            FED.cargar_parametros(m, p)
            loc[int(h)] = np.asarray(FED.evaluar(m, test, disp, FED.LOTE["fisio"])[1])
    info = dict(hogares_que_entrenan=len(tam), filas_por_hogar=json.dumps(tam))
    if patron is not None:
        info.update(
            rondas_sin_participantes=sin_part,
            fraccion_media_rondas_caido=float(
                np.mean([1 - sum(v) / S29.RONDAS for v in patron.values()])
            ),
        )
    return pt, yt, modelo, hist, loc, info


def main():
    for s in ("probs", "modelos"):
        (SALIDA / s).mkdir(parents=True, exist_ok=True)
    tabla0, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    tabla = tabla0[tabla0[etq].notna()]
    assert len(tabla) == len(tabla0)
    prueba = set(S29.M1.ACT_TEST)
    tn, base_p, _ = N.normalizar(tabla, cols, prueba)
    sin_de = tn[cols].isna().any(axis=1)
    tn = tn[~sin_de]
    tt0 = tabla[tabla.actor_id.isin(S29.M1.ACT_TEST)]
    excl = base_p[tabla.index.get_indexer(tt0.index)]
    ev = np.flatnonzero(~excl)  # La evaluación excluye las ventanas de línea base.
    iv, it = R12.dividir_val_test(len(tt0))
    sel, rep = iv[~excl[iv]], it[~excl[it]]
    G = (tt0.actor_id.astype(int).astype(str) + "_" + tt0.emotion_code.astype(str)).to_numpy()
    ver = {
        "test_ventanas": len(tt0),
        "evaluadas_sin_base": len(ev),
        "seleccion_n": len(sel),
        "reportada_n": len(rep),
    }
    P, corridas, hist_all, locs = {}, [], [], []
    for c in S29.plan():
        nombre = c["nombre6"].split(" ")[0]
        hog, test, media, desvio, fuera, tt = F01.datos_entrenamiento(tn, cols, etq, c)
        assert (tt.index == tt0.index).all()
        loc_ok = (
            c["tipo"] == "simulacion_6"
            and c["K"] == 10
            and c["tasa"] == 0
            and c["algoritmo"] != "centralizado"
        )
        p, y, modelo, hist, loc, info = entrenar_hist(
            hog, test, media, desvio, c["algoritmo"], c["tipo"] == "caida_16", loc_ok, ev
        )
        P[nombre] = (p, y)
        np.savez(SALIDA / "probs" / f"3A_norm_esc__{nombre}.npz", probs=p, labels=y)
        torch.save(modelo.state_dict(), SALIDA / "modelos" / f"3A_norm_esc__{nombre}.pt")
        u, _ = R12.elegir_umbral(p[sel], y[sel])
        v = valores(y[rep], p[rep], u)
        r95 = next(
            h["ronda"]
            for h in hist
            if h["auc_test_sin_base"] >= 0.95 * hist[-1]["auc_test_sin_base"]
        )
        extra = dict(
            corrida=nombre,
            tipo=c["tipo"],
            K=c["K"],
            algoritmo=c["algoritmo"],
            tasa=c["tasa"],
            rep=c["rep"],
        )
        corridas.append(
            {
                **extra,
                "umbral_seleccion": float(u),
                "auc_test_sin_base": float(auc(y[ev], p[ev])),
                "ronda_95_auc_final": r95,
                "perdida_ronda_1": hist[0]["perdida_local_media"],
                "perdida_ronda_50": hist[-1]["perdida_local_media"],
                "hogares_sin_fisio": json.dumps(sorted(int(h) for h in fuera)),
                **info,
                **{f"{k} (reportada)": x for k, x in v.items()},
            }
        )
        hist_all += [{**extra, **h} for h in hist]
        for h, pl in loc.items():
            ul, _ = R12.elegir_umbral(pl[sel], y[sel])
            locs.append(
                {
                    "algoritmo": c["algoritmo"],
                    "rol": "local",
                    "hogar": h,
                    "umbral": float(ul),
                    **valores(y[rep], pl[rep], ul),
                    "AUC test sin base": float(auc(y[ev], pl[ev])),
                }
            )
        if loc:
            locs.append(
                {
                    "algoritmo": c["algoritmo"],
                    "rol": "global",
                    "hogar": np.nan,
                    "umbral": float(u),
                    **v,
                    "AUC test sin base": float(auc(y[ev], p[ev])),
                }
            )
        print(
            f"{nombre:<55} AUC sin base {auc(y[ev], p[ev]):.4f}  u {u:.3f}  BA rep {v['BA']:.4f}  r95 {r95}",
            flush=True,
        )
    # Verificación: K10 = 02_normalizacion.py exactamente
    for alg in ALGS:
        z = np.load(SALIDA / "probs" / f"3A_norm__{OF6[alg]}.npz")
        ver[f"reproduce_02_{alg}_max_dif_prob"] = float(np.abs(P[OF6[alg]][0] - z["probs"]).max())
        ver[f"reproduce_02_{alg}_etiquetas_iguales"] = bool((P[OF6[alg]][1] == z["labels"]).all())
    # Se conserva la tolerancia de comparación con las probabilidades de referencia.
    ver["tolerancia"] = 1e-6
    assert all(ver[f"reproduce_02_{a}_max_dif_prob"] < 1e-6 for a in ALGS), ver
    assert all(ver[f"reproduce_02_{a}_etiquetas_iguales"] for a in ALGS), ver
    y = P[BASE10][1]
    # Contrastes de las familias 3, 6 y 7 del protocolo final.
    R = []

    def reg(fam, comp, met, res, principal):
        R.append(
            {"familia": fam, "comparacion": comp, "metrica": met, **res, "principal": principal}
        )

    L = pd.DataFrame(locs)
    F3 = "3. Global vs locales (fisiológico 3A normalizado)"
    for alg, d in L.groupby("algoritmo"):
        glob, lo = d[d.rol == "global"].iloc[0], d[d.rol == "local"]
        for met in ("AUC", "BA", "AUC test sin base"):
            dif = glob[met] - lo[met]
            t = stats.ttest_1samp(dif, 0)
            ic = t.confidence_interval(0.95)
            R.append(
                {
                    "familia": F3,
                    "comparacion": f"fisiológico 3A normalizado, {NOMBRE_ALG[alg]}: global vs locales",
                    "metrica": met,
                    "A": lo[met].mean(),
                    "B": glob[met],
                    "diferencia": dif.mean(),
                    "ic95_inf": ic.low,
                    "ic95_sup": ic.high,
                    "p_valor": t.pvalue,
                    "n_grupos": len(dif),
                    "principal": alg == "fedavg" and met == "AUC",
                    "dif_abs_max": float(np.abs(dif).max()),
                    "locales_mejores_que_el_global": float((dif < 0).mean()),
                }
            )
    L.to_csv(SALIDA / "norm_esc_locales.csv", index=False)
    ye, ge = y[ev], G[ev]
    F6 = "6. Hogares incompletos (vs 0 %) · fisiológico 3A normalizado"
    p0 = P[BASE10][0]
    for t_ in (0.2, 0.4, 0.6, 0.8):
        ps = [P[f"fisio_K10_a1_t{t_:g}_r{r}_fedavg_R50"][0][ev] for r in range(5)]
        reg(
            F6,
            f"fisiológico 3A normalizado: {t_:.0%} sin la modalidad vs 0 %",
            "AUC",
            prueba_pareada(
                ye,
                ge,
                lambda i: auc(ye[i], p0[ev][i]),
                lambda i: np.mean([auc(ye[i], q[i]) for q in ps]),
            ),
            t_ == 0.8,
        )
    F7 = "7. Caída intermitente (con vs sin caídas) · fisiológico 3A normalizado"
    pc = P[CAIDA][0]
    reg(
        F7,
        "fisiológico 3A normalizado",
        "AUC",
        prueba_pareada(ye, ge, lambda i: auc(ye[i], p0[ev][i]), lambda i: auc(ye[i], pc[ev][i])),
        True,
    )
    yr, gr = y[rep], G[rep]
    u0, uc = R12.elegir_umbral(p0[sel], y[sel])[0], R12.elegir_umbral(pc[sel], y[sel])[0]
    fb, fc = funciones_metricas(yr, p0[rep], u0), funciones_metricas(yr, pc[rep], uc)
    for met in ("BA", "recall violencia", "recall no violencia"):
        reg(F7, "fisiológico 3A normalizado", met, prueba_pareada(yr, gr, fb[met], fc[met]), True)
    pr = pd.DataFrame(R)
    pr["p_holm"] = np.nan
    for _, i in pr.groupby("familia").groups.items():
        pr.loc[i, "p_holm"] = holm(pr.loc[i, "p_valor"].to_numpy())
    pr["significativa"] = np.where(pr.p_holm < 0.05, "sí", "no")
    pr.to_csv(SALIDA / "norm_esc_pruebas.csv", index=False)
    pd.DataFrame(corridas).to_csv(SALIDA / "norm_esc_corridas.csv", index=False)
    pd.DataFrame(hist_all).to_csv(SALIDA / "norm_esc_historial.csv", index=False)
    (SALIDA / "norm_esc_verificacion.json").write_text(
        json.dumps(ver, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(ver, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    co = pd.DataFrame(corridas)
    print(
        co[
            [
                "corrida",
                "auc_test_sin_base",
                "umbral_seleccion",
                "BA (reportada)",
                "recall violencia (reportada)",
                "ronda_95_auc_final",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        pr[
            [
                "familia",
                "comparacion",
                "metrica",
                "A",
                "B",
                "diferencia",
                "ic95_inf",
                "ic95_sup",
                "p_valor",
                "p_holm",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
