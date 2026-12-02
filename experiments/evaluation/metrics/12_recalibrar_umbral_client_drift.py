"""Evalúa umbrales frente a la heterogeneidad mediante la división de selección y reporte del
protocolo.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from movifed.paths import ROOT
from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402

REGLA = "oficial"  # "oficial" o "selectiva"; se cambia con --regla

AQUI = ROOT / "experiments/evaluation/metrics"
BASELINE_DIR = ROOT / "experiments/federated/audio_fisio/resultados"
SALIDA = AQUI / "salida"

ESCENARIOS = [  # (modalidad, algoritmo, alfa, mu) -- los mismos que ilustran client drift en la matriz
    ("audio_xdv", "fedavg", 100, None),
    ("audio_xdv", "fedavg", 1, None),
    ("audio_xdv", "fedavg", 0.5, None),
    ("audio_xdv", "fedprox", 100, 0.01),
    ("audio_xdv", "fedprox", 1, 0.01),
    ("audio_xdv", "fedprox", 0.5, 0.01),
]


def nombre(modalidad, algoritmo, alfa, mu):
    mustr = f"_mu{mu:g}" if algoritmo == "fedprox" else ""
    return f"{modalidad}_K10_a{alfa:g}_t0_r0_{algoritmo}{mustr}_R50"


def dividir_val_test(n, frac_val=0.5, semilla=777):
    idx = np.random.RandomState(semilla).permutation(n)
    k = int(n * frac_val)
    return idx[:k], idx[k:]


def elegir_umbral(p_val, y_val):
    """Devuelve (umbral, se_adopta). Regla oficial: máxima BA en val, siempre (se_adopta indica
    solo si el umbral elegido es distinto de 0.5). La opción selectiva conserva la regla
    comparativa del protocolo.
    """
    if REGLA == "oficial":
        u = umbral_optimo_ba(p_val, y_val)
        return u, bool(u != 0.5)
    return _elegir_umbral_selectiva(p_val, y_val)


def _elegir_umbral_selectiva(p_val, y_val):
    """Regla comparativa: adopta el máximo de BA solo si no empeoran BA ni recall respecto a 0.5."""
    pred05 = (p_val > 0.5).astype(int)
    ba05 = balanced_accuracy_score(y_val, pred05)
    rec05 = recall_score(y_val, pred05, pos_label=1, zero_division=0)
    mejor_u, mejor_ba = 0.5, ba05
    for u in np.round(np.arange(0.05, 1.0, 0.05), 2):
        pred = (p_val > u).astype(int)
        ba = balanced_accuracy_score(y_val, pred)
        if ba > mejor_ba:
            mejor_ba, mejor_u = ba, float(u)
    rec_mejor = recall_score(y_val, (p_val > mejor_u).astype(int), pos_label=1, zero_division=0)
    adopta = (mejor_u != 0.5) and (rec_mejor >= rec05) and (mejor_ba >= ba05)
    return (mejor_u if adopta else 0.5), adopta


def metricas(p, y, u):
    pred = (p > u).astype(int)
    return {
        "ba": float(balanced_accuracy_score(y, pred)),
        "recall1": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "recall0": float(recall_score(y, pred, pos_label=0, zero_division=0)),
    }


def main():
    filas = []
    for modalidad, algoritmo, alfa, mu in ESCENARIOS:
        f = BASELINE_DIR / f"{nombre(modalidad, algoritmo, alfa, mu)}_probs_test.npz"
        if not f.exists():
            print(f"[saltado] falta {f.name}")
            continue
        d = np.load(f)
        p, y = d["probs"], d["labels"].astype(int)

        idx_val, idx_test = dividir_val_test(len(p))
        u, adopta = elegir_umbral(p[idx_val], y[idx_val])
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, p))

        m_05 = metricas(p[idx_test], y[idx_test], 0.5)
        m_u = metricas(p[idx_test], y[idx_test], u)

        filas.append(
            {
                "modalidad": modalidad,
                "algoritmo": algoritmo,
                "alfa": alfa,
                "n_val": len(idx_val),
                "n_test": len(idx_test),
                "auc": round(auc, 3),
                "umbral_elegido_en_val": u,
                "se_adopta": adopta,
                "test_ba_0.5": m_05["ba"],
                "test_recall1_0.5": m_05["recall1"],
                "test_ba_con_umbral": m_u["ba"],
                "test_recall1_con_umbral": m_u["recall1"],
                "ganancia_recall1": round(m_u["recall1"] - m_05["recall1"], 3),
            }
        )

    if not filas:
        print("No se encontró ningún archivo de línea base. Revisa BASELINE_DIR.")
        return
    tabla = pd.DataFrame(filas)
    pd.set_option("display.width", 160)
    print(f"Regla del umbral: {REGLA}\n" + tabla.to_string(index=False))
    if REGLA != "oficial":
        print("\n(regla de registro: no se sobrescribe el CSV publicado)")
        return
    SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(SALIDA / "12_recalibracion_umbral_client_drift.csv", index=False)
    print(f"\nGuardado: {SALIDA / '12_recalibracion_umbral_client_drift.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regla", choices=["oficial", "selectiva"], default="oficial")
    REGLA = ap.parse_args().regla
    main()
