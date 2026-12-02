"""Evalúa la decisión fusionada al retirar una modalidad en parte de los hogares."""

import json
import sys

from movifed.paths import ROOT

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,  # noqa: E402
    recall_score,
    roc_auc_score,
)

AQUI = ROOT / "experiments/missing_modalities"
RAIZ = ROOT
from movifed.fusion.fusion_tardia import ajustar_pesos, fusionar  # noqa: E402
from movifed.fusion.umbral_oficial import decidir, umbral_optimo_ba  # noqa: E402

D12 = RAIZ / "experiments/evaluation/people" / "salida"
D20 = RAIZ / "experiments/evaluation/thresholds" / "salida"
VENTANAS = RAIZ / "experiments/preprocessing/collected" / "salida" / "ventanas_fusion.csv"
GRUPOS = RAIZ / "experiments/baseline/maestro" / "salida" / "grupos_personas.csv"
SALIDA = AQUI / "salida"

ALGORITMOS = ("fedavg", "fedprox", "centralizado")
PROPORCIONES = (0, 20, 40, 60, 80)
SEMILLAS = range(10)
SEMILLA_BASE = 20261113
N_PLIEGUES = 5


def metricas(p, y, umbral):
    pred = decidir(p, umbral)
    return {
        "auc": roc_auc_score(y, p),
        "ba": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "recall_violencia": recall_score(y, pred, zero_division=0),
        "precision_violencia": precision_score(y, pred, zero_division=0),
        "recall_no_violencia": recall_score(y, pred, pos_label=0, zero_division=0),
        "precision_no_violencia": precision_score(y, pred, pos_label=0, zero_division=0),
    }


METRICAS = (
    "auc",
    "ba",
    "f1",
    "recall_violencia",
    "precision_violencia",
    "recall_no_violencia",
    "precision_no_violencia",
)


def hogar_de_test(asign):
    """Asigna hogar a cada (pliegue, clave) de test; conserva la primera aparición de cada clave."""
    vf = pd.read_csv(VENTANAS)
    g = pd.read_csv(GRUPOS)
    vf["unidad"] = "G" + vf.persona.map(dict(zip(g.persona, g.grupo_personas))).astype(str)
    out, compartidas = {}, 0
    for k in range(N_PLIEGUES):
        test_g = {x for x, v in asign.items() if v == k}
        sub = vf[vf.unidad.isin(test_g)]
        compartidas += int((sub.groupby("clip_key").hogar.nunique() > 1).sum())
        for c, h in sub.drop_duplicates("clip_key")[["clip_key", "hogar"]].itertuples(index=False):
            out[(k, c)] = int(h)
    return out, compartidas


def preparar(pred, hogares):
    """Por algoritmo y pliegue: probabilidades de test, pesos y umbral elegidos con hogares completos."""
    bloques, params = {}, []
    for alg in ALGORITMOS:
        for k in range(N_PLIEGUES):
            sel = (pred.pliegue == k) & (pred.algoritmo == alg)
            a = pred[sel & (pred.modalidad == "audio")].set_index("clave")
            p = pred[sel & (pred.modalidad == "pose")].set_index("clave")
            j = p.join(a[["p"]], rsuffix="_audio", how="inner")
            probs = np.column_stack([j.p, j.p_audio, np.full(len(j), np.nan)])
            y, val = j.y.to_numpy().astype(int), (j.split == "val").to_numpy()
            w = np.r_[ajustar_pesos(probs[val][:, :2], y[val]), 0.0]
            pf_val = fusionar(probs[val], np.tile([1.0, 1.0, 0.0], (val.sum(), 1)), "pesos", w)
            tau = umbral_optimo_ba(pf_val, y[val])
            tau_audio = umbral_optimo_ba(probs[val, 1], y[val])
            tau_pose = umbral_optimo_ba(probs[val, 0], y[val])
            t = ~val
            bloques[(alg, k)] = {
                "probs": probs[t],
                "y": y[t],
                "w": w,
                "tau": tau,
                "hogar": np.array([hogares[(k, c)] for c in j.index[t]]),
            }
            params.append(
                {
                    "algoritmo": alg,
                    "pliegue": k,
                    "peso_video": w[0],
                    "peso_audio": w[1],
                    "umbral_fusion": tau,
                    "umbral_audio": tau_audio,
                    "umbral_pose": tau_pose,
                    "n_test": int(t.sum()),
                }
            )
    return bloques, pd.DataFrame(params)


def sortear(semilla, k, proporcion, hogares_k):
    """Hogares incompletos del pliegue k y qué modalidad pierde cada uno (0 = video, 1 = audio)."""
    rng = np.random.default_rng([SEMILLA_BASE, semilla, k, proporcion])
    n = int(np.floor(proporcion / 100 * len(hogares_k) + 0.5))
    elegidos = rng.choice(hogares_k, size=n, replace=False)
    pierde = rng.integers(0, 2, size=n)
    return dict(zip(elegidos.tolist(), pierde.tolist()))


def evaluar(bloques, sorteo, modo):
    """Fusión agrupada de los 5 pliegues. modo: 'azar', 'pierde_audio' o 'pierde_video'."""
    P, Y, T, afect = [], [], [], 0
    for k in range(N_PLIEGUES):
        b = bloques[k]
        m = np.tile([1.0, 1.0, 0.0], (len(b["y"]), 1))
        for h, pierde in sorteo[k].items():
            col = {"azar": pierde, "pierde_audio": 1, "pierde_video": 0}[modo]
            sel = b["hogar"] == h
            m[sel, col] = 0.0
            afect += int(sel.sum())
        P.append(fusionar(b["probs"], m, "pesos", b["w"]))
        Y.append(b["y"])
        T.append(np.full(len(b["y"]), b["tau"]))
    P, Y, T = np.concatenate(P), np.concatenate(Y), np.concatenate(T)
    assert not np.isnan(P).any()
    return {**metricas(P, Y, T), "ventanas_afectadas": afect / len(Y)}


def main():
    SALIDA.mkdir(exist_ok=True)
    asign = json.loads((D12 / "pliegues.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(D12 / "predicciones_recolectadas.csv")
    hogares, compartidas = hogar_de_test(asign)
    bloques, params = preparar(pred, hogares)
    params.to_csv(SALIDA / "parametros_por_pliegue.csv", index=False)
    hog_k = {k: np.array(sorted(set(bloques[("fedavg", k)]["hogar"]))) for k in range(N_PLIEGUES)}

    # Se comprueban las referencias de validación y fusión con hogares completos.
    ver = []
    ref20 = pd.read_csv(D20 / "umbral_fusion_pose_audio_pliegues.csv")
    m = params.merge(ref20, on=["algoritmo", "pliegue"])
    assert len(m) == 15
    ver.append(
        {
            "chequeo": "pesos = 20. (3 decimales)",
            "ok": bool((np.round(m.peso_video_x, 3) == m.peso_video_y).all()),
        }
    )
    ver.append(
        {"chequeo": "umbral fusión = 20.", "ok": bool(np.allclose(m.umbral_fusion, m.umbral_val))}
    )
    agr12 = pd.read_csv(D12 / "metricas_agrupadas.csv")
    agr20 = pd.read_csv(D20 / "umbral_fusion_pose_audio.csv")
    for alg in ALGORITMOS:
        P = np.concatenate(
            [
                fusionar(
                    bloques[(alg, k)]["probs"],
                    np.tile([1.0, 1.0, 0.0], (len(bloques[(alg, k)]["y"]), 1)),
                    "pesos",
                    bloques[(alg, k)]["w"],
                )
                for k in range(N_PLIEGUES)
            ]
        )
        Y = np.concatenate([bloques[(alg, k)]["y"] for k in range(N_PLIEGUES)])
        T = np.concatenate(
            [
                np.full(len(bloques[(alg, k)]["y"]), bloques[(alg, k)]["tau"])
                for k in range(N_PLIEGUES)
            ]
        )
        r12 = agr12[(agr12.modalidad == "pose+audio") & (agr12.algoritmo == alg)].iloc[0]
        r20 = agr20[(agr20.algoritmo == alg) & (agr20.tipo_umbral == "optimo_val")].iloc[0]
        m05, mof = metricas(P, Y, 0.5), metricas(P, Y, T)
        ver += [
            {
                "chequeo": f"{alg}: AUC fusión = 12.",
                "valor": m05["auc"],
                "referencia": r12.auc,
                "ok": bool(np.isclose(m05["auc"], r12.auc, atol=1e-12)),
            },
            {
                "chequeo": f"{alg}: BA fusión umbral 0.5 = 12.",
                "valor": m05["ba"],
                "referencia": r12.ba,
                "ok": bool(np.isclose(m05["ba"], r12.ba, atol=1e-12)),
            },
            {
                "chequeo": f"{alg}: BA fusión umbral oficial = 20.",
                "valor": mof["ba"],
                "referencia": r20.ba,
                "ok": bool(np.isclose(mof["ba"], r20.ba, atol=1e-12)),
            },
            {
                "chequeo": f"{alg}: recall violencia umbral oficial = 20.",
                "valor": mof["recall_violencia"],
                "referencia": r20.recall_violencia,
                "ok": bool(np.isclose(mof["recall_violencia"], r20.recall_violencia, atol=1e-12)),
            },
        ]
        for mod, col in (("audio", 1), ("pose", 0)):
            r = agr12[(agr12.modalidad == mod) & (agr12.algoritmo == alg)].iloc[0]
            Pm = np.concatenate([bloques[(alg, k)]["probs"][:, col] for k in range(N_PLIEGUES)])
            ver.append(
                {
                    "chequeo": f"{alg}: AUC {mod} solo = 12.",
                    "valor": roc_auc_score(Y, Pm),
                    "referencia": r.auc,
                    "ok": bool(np.isclose(roc_auc_score(Y, Pm), r.auc, atol=1e-12)),
                }
            )
    ver = pd.DataFrame(ver)
    ver.to_csv(SALIDA / "verificacion_contra_12_y_20.csv", index=False)

    # Referencias de modalidad única
    ref = []
    for alg in ALGORITMOS:
        Y = np.concatenate([bloques[(alg, k)]["y"] for k in range(N_PLIEGUES)])
        for mod, col in (("audio solo", 1), ("pose solo", 0)):
            pr = params[params.algoritmo == alg].set_index("pliegue")
            tcol = "umbral_audio" if col == 1 else "umbral_pose"
            P = np.concatenate([bloques[(alg, k)]["probs"][:, col] for k in range(N_PLIEGUES)])
            T = np.concatenate(
                [np.full(len(bloques[(alg, k)]["y"]), pr.loc[k, tcol]) for k in range(N_PLIEGUES)]
            )
            ref.append({"algoritmo": alg, "sistema": mod, **metricas(P, Y, T)})
    ref = pd.DataFrame(ref)
    ref.to_csv(SALIDA / "referencia_modalidad_unica.csv", index=False)

    # Sorteos y fusión con hogares incompletos
    filas, sorteos = [], []
    for s in SEMILLAS:
        for prop in PROPORCIONES:
            sorteo = {k: sortear(s, k, prop, hog_k[k]) for k in range(N_PLIEGUES)}
            for k, d in sorteo.items():
                for h, pierde in d.items():
                    sorteos.append(
                        {
                            "semilla": s,
                            "proporcion": prop,
                            "pliegue": k,
                            "hogar": h,
                            "pierde": "audio" if pierde == 1 else "video",
                        }
                    )
            for alg in ALGORITMOS:
                bl = {k: bloques[(alg, k)] for k in range(N_PLIEGUES)}
                for modo in ("azar", "pierde_audio", "pierde_video"):
                    filas.append(
                        {
                            "algoritmo": alg,
                            "proporcion": prop,
                            "modo": modo,
                            "semilla": s,
                            "hogares_incompletos": sum(len(d) for d in sorteo.values()),
                            **evaluar(bl, sorteo, modo),
                        }
                    )
    por_semilla = pd.DataFrame(filas)
    por_semilla.to_csv(SALIDA / "metricas_por_semilla.csv", index=False)
    pd.DataFrame(sorteos).to_csv(SALIDA / "sorteos_hogares.csv", index=False)

    cols = list(METRICAS) + ["ventanas_afectadas"]
    resumen = por_semilla.groupby(["modo", "algoritmo", "proporcion"], sort=False)[cols].agg(
        ["mean", "std"]
    )
    resumen.columns = [f"{a}_{'media' if b == 'mean' else 'de'}" for a, b in resumen.columns]
    resumen = resumen.reset_index()
    mejor = (
        ref.groupby("algoritmo")[["auc", "ba"]]
        .max()
        .rename(columns={"auc": "mejor_auc_solo", "ba": "mejor_ba_solo"})
    )
    resumen = resumen.merge(mejor, on="algoritmo")
    resumen["fusion_bajo_mejor_auc"] = resumen.auc_media < resumen.mejor_auc_solo
    resumen["fusion_bajo_mejor_ba"] = resumen.ba_media < resumen.mejor_ba_solo
    resumen.to_csv(SALIDA / "resumen_fusion_hogares_incompletos.csv", index=False)

    pd.set_option("display.width", 250)
    print(
        f"Ventanas de test compartidas por dos hogares (asignadas al primero, como en 12.): {compartidas}"
    )
    print("Hogares de test por pliegue:", {k: v.tolist() for k, v in hog_k.items()})
    print("\nVerificación:\n" + ver.to_string(index=False))
    print(
        "\nReferencia (hogares completos, umbral oficial de cada modalidad):\n"
        + ref.round(3).to_string(index=False)
    )
    for modo in ("azar", "pierde_audio", "pierde_video"):
        r = resumen[resumen.modo == modo]
        print(
            f"\nModo {modo}:\n"
            + r[["algoritmo", "proporcion"] + [f"{c}_{x}" for c in cols for x in ("media", "de")]]
            .round(3)
            .to_string(index=False)
        )
    if not ver.ok.all():
        raise SystemExit("FALLA LA VERIFICACIÓN")


if __name__ == "__main__":
    main()
