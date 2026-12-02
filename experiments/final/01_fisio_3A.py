"""Entrena y evalúa el fisiológico 3A sin normalización por persona.

Se conserva el motor de referencia y la selección del umbral en una mitad del test. Sus salidas
son la referencia de la normalización final.
"""

import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from movifed.paths import ROOT
from movifed.evaluation.statistics import (
    ALGS,
    NOMBRE_ALG,
    RAIZ,
    AQUI,
    SEMILLA,
    auc,
    cargar,
    con_ic,
    funciones_metricas,
    holm,
    prueba_pareada,
    valores,
)

S29 = cargar("sim29", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py")
M1, FED, D = S29.M1, S29.FED, S29.D
R12 = cargar("r12", ROOT / "experiments/evaluation/metrics/12_recalibrar_umbral_client_drift.py")
SALIDA = AQUI / "salida"
P27 = RAIZ / "experiments/baseline/physiological_3a" / "salida" / "probs"
RES6 = RAIZ / "experiments/federated/audio_fisio" / "resultados"
D16 = RAIZ / "experiments/disconnections" / "salida"
D20 = RAIZ / "experiments/evaluation/thresholds" / "salida"


def entrenar_hist(hog, test, media, desvio, algoritmo, caida, locales):
    """Entrena con el orden del motor fisiológico y guarda el historial por ronda.
    Con locales=True conserva los parámetros de cada hogar antes de la última agregación."""
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    rng = random.Random(SEMILLA)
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
        hist.append(
            {
                "ronda": ronda + 1,
                "perdida_local_media": float(np.mean(perd)) if perd else np.nan,
                "auc_test": float(auc(np.asarray(y_test).astype(int), np.asarray(p_test))),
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
    return np.asarray(p_test), np.asarray(y_test).astype(int), modelo, hist, loc, info


def datos_entrenamiento(tabla, cols, etq, c):
    """Construye los hogares de la partición fisiológica previa, sin reservar actores para validación."""
    fuera = S29.excluidos(c["K"], c["tasa"], c["rep"])
    man = pd.read_csv(D.MANIFIESTOS / f"fisio_K{c['K']}.csv")
    ent = tabla[tabla.actor_id.isin(man.actor_id)]
    media, desvio = ent[cols].mean().values, ent[cols].std().values
    hog = {}
    for h, g in man.groupby("hogar"):
        if h in fuera:
            continue
        t = tabla[tabla.actor_id.isin(g.actor_id)]
        if len(t):
            hog[h] = D.TablaFisio(t[cols].values, t[etq].values)
    tt = tabla[tabla.actor_id.isin(M1.ACT_TEST)]
    return hog, D.TablaFisio(tt[cols].values, tt[etq].values), media, desvio, fuera, tt


def mitad(p, y):
    iv, it = R12.dividir_val_test(len(p))
    u, _ = R12.elegir_umbral(p[iv], y[iv])
    return float(u), iv, it


def main():
    for s in ("probs", "modelos"):
        (SALIDA / s).mkdir(parents=True, exist_ok=True)
    tabla, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    tabla = tabla[tabla[etq].notna()]
    ver, corridas, hist_all, filas, locs = {}, [], [], [], []
    G = None
    P = {}
    for c in S29.plan():
        nombre = c["nombre6"].split(" ")[0]
        hog, test, media, desvio, fuera, tt = datos_entrenamiento(tabla, cols, etq, c)
        loc_ok = (
            c["tipo"] == "simulacion_6"
            and c["K"] == 10
            and c["tasa"] == 0
            and c["algoritmo"] != "centralizado"
        )
        p, y, modelo, hist, loc, info = entrenar_hist(
            hog, test, media, desvio, c["algoritmo"], c["tipo"] == "caida_16", loc_ok
        )
        g = (tt.actor_id.astype(int).astype(str) + "_" + tt.emotion_code.astype(str)).to_numpy()
        G = g if G is None else G
        assert (G == g).all() and len(p) == 1316
        P[nombre] = (p, y)
        np.savez(SALIDA / "probs" / f"3A__{nombre}.npz", probs=p, labels=y)
        torch.save(modelo.state_dict(), SALIDA / "modelos" / f"3A__{nombre}.pt")
        u, iv, it = mitad(p, y)
        v = valores(y[it], p[it], u)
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
                "umbral_mitad_test": u,
                "auc_test_completo": float(auc(y, p)),
                "hogares_sin_fisio": json.dumps(sorted(int(h) for h in fuera)),
                **info,
                **{f"{k} (mitad)": x for k, x in v.items()},
            }
        )
        hist_all += [{**extra, **h} for h in hist]
        for h, pl in loc.items():
            ul, _, _ = mitad(pl, y)
            vl = valores(y[it], pl[it], ul)
            locs.append(
                {
                    "algoritmo": c["algoritmo"],
                    "rol": "local",
                    "hogar": h,
                    "umbral": ul,
                    **vl,
                    "p": pl,
                }
            )
        if loc:
            locs.append(
                {
                    "algoritmo": c["algoritmo"],
                    "rol": "global",
                    "hogar": np.nan,
                    "umbral": u,
                    **v,
                    "p": p,
                }
            )
        print(
            f"{nombre:<55} AUC test {auc(y, p):.4f}  u {u:.3f}  BA mitad {v['BA']:.4f}", flush=True
        )
    # Se contrastan las referencias sin federar y FedAvg con la misma partición 3A.
    for alg, n in (
        ("centralizado", "fisio_K10_a100_t0_r0_centralizado_R50"),
        ("fedavg", "fisio_K10_a1_t0_r0_fedavg_R50"),
    ):
        z = np.load(P27 / f"3A_sin_4_de_la_etiqueta_{alg}.npz")
        ver[f"reproduce_27_{alg}_max_dif_prob"] = float(np.abs(P[n][0] - z["probs"]).max())
        ver[f"reproduce_27_{alg}_etiquetas_iguales"] = bool((P[n][1] == z["labels"]).all())
    y = P["fisio_K10_a1_t0_r0_fedavg_R50"][1]
    o6 = np.load(RES6 / "fisio_K10_a1_t0_r0_fedavg_R50_probs_test.npz")
    ver["etiquetas_de_test_que_cambian_frente_a_6"] = int((o6["labels"].astype(int) != y).sum())
    ver["prevalencia_test_3A"] = float(y.mean())
    ver["prevalencia_test_6"] = float(o6["labels"].mean())
    _, iv, it = mitad(*P["fisio_K10_a1_t0_r0_fedavg_R50"])
    ver["mitad_test_n"] = int(len(it))
    ver["mitad_test_positivos_3A"] = int(y[it].sum())
    ver["mitad_test_positivos_6"] = int(o6["labels"][it].sum())
    # La tabla principal usa la mitad de reporte del test e incluye la referencia fisiológica previa.
    o20 = pd.read_csv(D20 / "fisio_oficial_umbral.csv")
    OF = {
        "centralizado": "fisio_K10_a100_t0_r0_centralizado_R50",
        "fedavg": "fisio_K10_a1_t0_r0_fedavg_R50",
        "fedprox": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
    }
    yt, gt = y[it], G[it]
    for alg in ALGS:
        p, _ = P[OF[alg]]
        u, _, _ = mitad(p, y)
        r = o20[(o20.algoritmo == alg) & (o20.tipo_umbral == "calibrado")].iloc[0]
        pa = np.load(RES6 / f"{OF[alg]}_probs_test.npz")
        ya = pa["labels"].astype(int)
        filas.append(
            {
                "modelo": "fisiológico 3A (62.)",
                "algoritmo": NOMBRE_ALG[alg],
                "umbral": u,
                "n": len(it),
                "positivos": int(yt.sum()),
                "prevalencia": float(yt.mean()),
                **con_ic(yt, gt, p[it], u),
            }
        )
        filas.append(
            {
                "modelo": "fisiológico anterior (6./20.)",
                "algoritmo": NOMBRE_ALG[alg],
                "umbral": float(r.umbral),
                "n": len(it),
                "positivos": int(ya[it].sum()),
                "prevalencia": float(ya[it].mean()),
                **con_ic(ya[it], gt, pa["probs"][it].astype(float), float(r.umbral)),
            }
        )
        ver[f"anterior_{alg}_reproduce_20_BA"] = bool(
            abs(filas[-1]["BA"] - r.ba) < 1e-3 and abs(filas[-1]["AUC"] - r.auc) < 1e-3
        )
    pd.DataFrame(filas).to_csv(SALIDA / "metricas.csv", index=False)
    # Contrastes agrupados por familia.
    R = []

    def reg(fam, comp, met, res, principal):
        R.append(
            {"familia": fam, "comparacion": comp, "metrica": met, **res, "principal": principal}
        )

    F1_ = "1. Modelo global · Fisiológico 3A"
    for a, b in (("centralizado", "fedavg"), ("centralizado", "fedprox"), ("fedavg", "fedprox")):
        pa_, pb_ = P[OF[a]][0][it], P[OF[b]][0][it]
        fa = funciones_metricas(yt, pa_, mitad(P[OF[a]][0], y)[0])
        fb = funciones_metricas(yt, pb_, mitad(P[OF[b]][0], y)[0])
        for met in fa:
            reg(
                F1_,
                f"fisiológico 3A: {NOMBRE_ALG[b]} vs {NOMBRE_ALG[a]}",
                met,
                prueba_pareada(yt, gt, fa[met], fb[met]),
                met in ("AUC", "BA") and (a, b) != ("centralizado", "fedprox"),
            )
    F2 = "2. Umbral calibrado (fisiológico 3A)"
    for alg in ALGS:
        p = P[OF[alg]][0]
        u = mitad(p, y)[0]
        f05, fu = funciones_metricas(yt, p[it], 0.5), funciones_metricas(yt, p[it], u)
        for met in ("recall violencia", "recall no violencia", "precisión violencia", "BA"):
            reg(
                F2,
                f"fisiológico 3A, {NOMBRE_ALG[alg]}: calibrado vs 0.5",
                met,
                prueba_pareada(yt, gt, f05[met], fu[met]),
                alg == "fedavg" and met in ("recall violencia", "BA"),
            )
    F3 = "3. Global vs locales (fisiológico 3A)"
    L = pd.DataFrame(locs)
    from scipy import stats

    for alg, d in L.groupby("algoritmo"):
        glob, lo = d[d.rol == "global"].iloc[0], d[d.rol == "local"]
        for met in ("AUC", "BA"):
            dif = glob[met] - lo[met]
            t = stats.ttest_1samp(dif, 0)
            ic = t.confidence_interval(0.95)
            R.append(
                {
                    "familia": F3,
                    "comparacion": f"fisiológico 3A, {NOMBRE_ALG[alg]}: global vs locales",
                    "metrica": met,
                    "A": lo[met].mean(),
                    "B": glob[met],
                    "diferencia": dif.mean(),
                    "ic95_inf": ic.low,
                    "ic95_sup": ic.high,
                    "p_valor": t.pvalue,
                    "n_grupos": len(dif),
                    "principal": alg == "fedavg" and met == "AUC",
                    "locales_mejores_que_el_global": float((dif < 0).mean()),
                }
            )
    L.drop(columns="p").to_csv(SALIDA / "locales.csv", index=False)
    F6 = "6. Hogares incompletos (vs 0 %) · fisiológico 3A"
    p0 = P["fisio_K10_a1_t0_r0_fedavg_R50"][0]
    for t_ in (0.2, 0.4, 0.6, 0.8):
        ps = [P[f"fisio_K10_a1_t{t_:g}_r{r}_fedavg_R50"][0] for r in range(5)]
        reg(
            F6,
            f"fisiológico 3A: {t_:.0%} sin la modalidad vs 0 %",
            "AUC",
            prueba_pareada(
                y, G, lambda i: auc(y[i], p0[i]), lambda i: np.mean([auc(y[i], q[i]) for q in ps])
            ),
            t_ == 0.8,
        )
    F7 = "7. Caída intermitente (con vs sin caídas) · fisiológico 3A"
    pc = P["fisio_K10_a1_pcaer0.1_pvolver0.3_fedavg_R50_s20260926"][0]
    reg(
        F7,
        "fisiológico 3A",
        "AUC",
        prueba_pareada(y, G, lambda i: auc(y[i], p0[i]), lambda i: auc(y[i], pc[i])),
        True,
    )
    fb, fc = (
        funciones_metricas(yt, p0[it], mitad(p0, y)[0]),
        funciones_metricas(yt, pc[it], mitad(pc, y)[0]),
    )
    for met in ("BA", "recall violencia"):
        reg(F7, "fisiológico 3A", met, prueba_pareada(yt, gt, fb[met], fc[met]), True)
    pr = pd.DataFrame(R)
    pr["p_holm"] = np.nan
    for f, i in pr.groupby("familia").groups.items():
        pr.loc[i, "p_holm"] = holm(pr.loc[i, "p_valor"].to_numpy())
    pr["significativa"] = np.where(pr.p_holm < 0.05, "sí", "no")
    pr.to_csv(SALIDA / "pruebas.csv", index=False)
    pd.DataFrame(corridas).to_csv(SALIDA / "corridas.csv", index=False)
    pd.DataFrame(hist_all).to_csv(SALIDA / "historial.csv", index=False)
    (SALIDA / "verificaciones.json").write_text(
        json.dumps(ver, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(ver, indent=1))
    pd.set_option("display.width", 250)
    print(
        pd.DataFrame(filas)[
            [
                "modelo",
                "algoritmo",
                "umbral",
                "n",
                "positivos",
                "AUC",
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


if __name__ == "__main__":
    main()
