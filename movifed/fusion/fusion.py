"""Calibración por modalidad y fusión tardía de las probabilidades globales.

Temperaturas y pesos se ajustan en validación; la evaluación se realiza sobre el test
correspondiente.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/multimodal/previous"
RAIZ = ROOT
from movifed.fusion.calibration_utils import expected_calibration_error, fit_temperature  # noqa: E402
from movifed.fusion.fusion_tardia import MODALIDADES, ajustar_pesos, fusionar  # noqa: E402

DATOS = RAIZ / "experiments/preprocessing/collected" / "salida"
ESCENARIOS = (
    RAIZ
    / "experiments/preprocessing/homes"
    / "manifiestos"
    / "escenarios_modalidades_faltantes.csv"
)
LOGITS = AQUI / "logits"
SALIDA = AQUI / "resultados"
PRINCIPAL = "fedavg_a1"
METODOS = ("media", "logit", "pesos")
COMBINACIONES = {"audio+video": ("video", "audio"), "audio+video+fisio": MODALIDADES}
N_BOOTSTRAP, SEMILLA = 1000, 20260926


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def metricas(p, y):
    ok = ~np.isnan(p)
    p, y = p[ok], y[ok]
    pred = (p > 0.5).astype(int)
    dos_clases = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "ba": float(balanced_accuracy_score(y, pred)) if dos_clases else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, p)) if dos_clases else np.nan,
        "ece": expected_calibration_error(p, y)[0],
        "brier": float(brier_score_loss(y, p)),
    }


def mascara_completa(combo, n):
    return np.tile([1.0 if m in combo else 0.0 for m in MODALIDADES], (n, 1))


def bootstrap_ic(p, y, grupos, rng):
    """IC 95 % de BA y AUC remuestreando grupos de partición (eventos) con reposición."""
    unicos = np.unique(grupos)
    idx_de = {g: np.flatnonzero(grupos == g) for g in unicos}
    ba, auc = [], []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([idx_de[g] for g in rng.choice(unicos, len(unicos))])
        if len(np.unique(y[idx])) < 2:
            continue
        m = metricas(p[idx], y[idx])
        ba.append(m["ba"])
        auc.append(m["auc"])
    return {
        "ba_ic95": np.percentile(ba, [2.5, 97.5]).round(3).tolist(),
        "auc_ic95": np.percentile(auc, [2.5, 97.5]).round(3).tolist(),
    }


def main():
    global PRINCIPAL, SALIDA
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--principal", default=PRINCIPAL, help="configuración con detalle por hogar e IC"
    )
    ap.add_argument(
        "--logits",
        nargs="+",
        default=["logits"],
        help="carpetas con <config>.npz (relativas a esta carpeta)",
    )
    ap.add_argument(
        "--salida", default="resultados", help="carpeta de resultados (relativa a esta carpeta)"
    )
    args = ap.parse_args()
    PRINCIPAL, SALIDA = args.principal, AQUI / args.salida
    archivos = sorted(f for d in args.logits for f in (AQUI / d).glob("*.npz"))
    SALIDA.mkdir(parents=True, exist_ok=True)
    vf = pd.read_csv(DATOS / "ventanas_fusion.csv")
    fisio_y = pd.read_csv(
        DATA_ROOT
        / "senales_fisiologicas/modelos_y_features"
        / "SEÑALES_FISIO"
        / "features_fisio.csv"
    ).riesgo_bin_true.values
    assert (fisio_y[vf.fila_fisio] == vf.etiqueta).all(), (
        "el emparejamiento fisiológico no respeta la clase"
    )
    y = vf.etiqueta.to_numpy()
    val, test = (vf.split == "val").to_numpy(), (vf.split == "test").to_numpy()
    yv, yt = y[val], y[test]
    esc = pd.read_csv(ESCENARIOS)
    esc = esc[esc.K == 10]
    hogar_t = vf.hogar.to_numpy()[test]
    rng = np.random.default_rng(SEMILLA)

    filas, temps, filas_esc, resumen = [], [], [], {}
    for archivo in archivos:
        config = archivo.stem
        z = np.load(archivo)
        L = np.stack(
            [z["video"][vf.idx_audio], z["audio"][vf.idx_audio], z["fisio"][vf.fila_fisio]], axis=1
        )

        T = np.array([fit_temperature(L[val, k], yv) for k in range(3)])
        P_cruda, P = sigmoid(L), sigmoid(L / T)
        pesos = ajustar_pesos(P[val], yv)
        temps.append(
            {
                "config": config,
                **{f"T_{m}": round(t, 3) for m, t in zip(MODALIDADES, T)},
                **{f"peso_{m}": round(w, 3) for m, w in zip(MODALIDADES, pesos)},
            }
        )

        for k, mod in enumerate(MODALIDADES):
            filas.append(
                {
                    "config": config,
                    "entrada": mod,
                    "metodo": "sin calibrar",
                    **metricas(P_cruda[test, k], yt),
                }
            )
            filas.append(
                {
                    "config": config,
                    "entrada": mod,
                    "metodo": "calibrado",
                    **metricas(P[test, k], yt),
                }
            )
        fusionadas = {}
        for nombre, combo in COMBINACIONES.items():
            for metodo in METODOS:
                p = fusionar(
                    P[test],
                    mascara_completa(combo, test.sum()),
                    metodo,
                    pesos if metodo == "pesos" else None,
                )
                fusionadas[(nombre, metodo)] = p
                filas.append(
                    {"config": config, "entrada": nombre, "metodo": metodo, **metricas(p, yt)}
                )

        # Hogares incompletos: cada hogar incompleto pierde la modalidad indicada en el escenario
        for (tasa, rep), g in esc.groupby(["tasa_incompletos", "repeticion"]):
            falta = dict(zip(g.hogar, g.modalidad_faltante.fillna("")))
            m = np.ones((test.sum(), 3))
            for k, mod in enumerate(MODALIDADES):
                m[:, k] = [0.0 if falta.get(h) == mod else 1.0 for h in hogar_t]
            for metodo in ("logit", "pesos"):
                p = fusionar(P[test], m, metodo, pesos if metodo == "pesos" else None)
                filas_esc.append(
                    {
                        "config": config,
                        "tasa": tasa,
                        "rep": rep,
                        "metodo": metodo,
                        "ventanas_sin_video": int((m[:, 0] == 0).sum()),
                        "ventanas_sin_audio": int((m[:, 1] == 0).sum()),
                        "ventanas_sin_fisio": int((m[:, 2] == 0).sum()),
                        **metricas(p, yt),
                    }
                )

        if config == PRINCIPAL:
            grupos_t = vf.grupo.to_numpy()[test]
            ic = {
                mod: bootstrap_ic(P[test, k], yt, grupos_t, rng)
                for k, mod in enumerate(MODALIDADES)
            }
            for nombre in COMBINACIONES:
                ic[f"{nombre} (pesos)"] = bootstrap_ic(
                    fusionadas[(nombre, "pesos")], yt, grupos_t, rng
                )
            resumen["ic95_bootstrap_por_evento"] = ic
            por_hogar = []
            for h in sorted(np.unique(hogar_t)):
                sel = hogar_t == h
                for nombre, p in [(m, P[test, k]) for k, m in enumerate(MODALIDADES)] + [
                    (f"{n} (pesos)", fusionadas[(n, "pesos")]) for n in COMBINACIONES
                ]:
                    por_hogar.append({"hogar": h, "entrada": nombre, **metricas(p[sel], yt[sel])})
            pd.DataFrame(por_hogar).to_csv(SALIDA / f"por_hogar_{PRINCIPAL}.csv", index=False)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "metricas_test.csv", index=False)
    pd.DataFrame(temps).to_csv(SALIDA / "temperaturas_y_pesos.csv", index=False)
    escen = pd.DataFrame(filas_esc)
    escen.to_csv(SALIDA / "escenarios_incompletos.csv", index=False)
    resumen_esc = (
        escen.groupby(["config", "metodo", "tasa"])[["ba", "f1", "auc"]]
        .agg(["mean", "std"])
        .round(3)
    )
    resumen_esc.to_csv(SALIDA / "escenarios_incompletos_resumen.csv")
    resumen.update(
        {
            "principal": PRINCIPAL,
            "n_val": int(val.sum()),
            "n_test": int(test.sum()),
            "positivos_test": int(yt.sum()),
        }
    )
    (SALIDA / f"resumen_{PRINCIPAL}.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pd.set_option("display.width", 200)
    print(f"val: {val.sum()} ventanas | test: {test.sum()} ventanas ({yt.sum()} V)\n")
    print(pd.DataFrame(temps).to_string(index=False))
    t = tabla[tabla.metodo.isin(["calibrado", "pesos"])].pivot_table(
        index="config", columns="entrada", values="auc"
    )
    print("\nAUC en test (unimodal calibrado; fusión con pesos):")
    print(t.round(3).to_string())
    t = tabla[tabla.metodo.isin(["calibrado", "pesos"])].pivot_table(
        index="config", columns="entrada", values="ba"
    )
    print("\nBA en test:")
    print(t.round(3).to_string())
    print(f"\nPrincipal ({PRINCIPAL}), todas las filas:")
    print(tabla[tabla.config == PRINCIPAL].drop(columns="config").round(3).to_string(index=False))
    print(f"\nHogares incompletos ({PRINCIPAL}, pesos):")
    print(resumen_esc.loc[(PRINCIPAL, "pesos")].to_string())
    print("\nIC 95 % (bootstrap por evento):")
    print(json.dumps(resumen["ic95_bootstrap_por_evento"], indent=1))


if __name__ == "__main__":
    main()
