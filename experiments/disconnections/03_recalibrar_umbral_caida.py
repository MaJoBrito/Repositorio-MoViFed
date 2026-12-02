"""Evalúa la selección de umbrales tras las desconexiones con la división de selección y reporte
del protocolo.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from movifed.paths import ROOT
from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402

REGLA = "oficial"  # "oficial" o "selectiva"; se cambia con --regla

AQUI = ROOT / "experiments/disconnections"
BASELINE_DIR = ROOT / "experiments/federated/audio_fisio/resultados"
SALIDA = AQUI / "salida"

ESCENARIOS = [  # (modalidad, alfa) de los escenarios con desconexiones.
    ("audio_xdv", 100),
    ("audio_xdv", 1),
    ("fisio", 1),  # Video con caídas: experiments/federated/pose
]


def nombre_base(modalidad, alfa):
    return f"{modalidad}_K10_a{alfa:g}_t0_r0_fedavg_R50"


def nombre_caida(modalidad, alfa):
    return f"{modalidad}_K10_a{alfa:g}_pcaer0.1_pvolver0.3_fedavg_R50_s20260926"


def dividir_val_test(n, frac_val=0.5, semilla=777):
    idx = np.random.RandomState(semilla).permutation(n)
    k = int(n * frac_val)
    return idx[:k], idx[k:]


def elegir_umbral(p_val, y_val):
    """Devuelve (umbral, se_adopta, ba_val_0.5, recall1_val_0.5). Regla oficial: máxima BA en val,
    siempre (se_adopta indica solo si el umbral es distinto de 0.5). La opción selectiva
    conserva la regla comparativa del protocolo.
    """
    if REGLA == "oficial":
        pred05 = (p_val > 0.5).astype(int)
        u = umbral_optimo_ba(p_val, y_val)
        return (
            u,
            bool(u != 0.5),
            balanced_accuracy_score(y_val, pred05),
            recall_score(y_val, pred05, pos_label=1, zero_division=0),
        )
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
    pred_mejor = (p_val > mejor_u).astype(int)
    rec_mejor = recall_score(y_val, pred_mejor, pos_label=1, zero_division=0)
    adopta = (mejor_u != 0.5) and (rec_mejor >= rec05) and (mejor_ba >= ba05)
    return (mejor_u if adopta else 0.5), adopta, ba05, rec05


def metricas(p, y, u):
    pred = (p > u).astype(int)
    return {
        "ba": float(balanced_accuracy_score(y, pred)),
        "recall1": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "recall0": float(recall_score(y, pred, pos_label=0, zero_division=0)),
    }


def main():
    filas = []
    for modalidad, alfa in ESCENARIOS:
        f_base = BASELINE_DIR / f"{nombre_base(modalidad, alfa)}_probs_test.npz"
        f_caida = SALIDA / f"{nombre_caida(modalidad, alfa)}_probs_test.npz"
        if not f_base.exists() or not f_caida.exists():
            print(
                f"[saltado] falta {'línea base' if not f_base.exists() else 'corrida con caída'} "
                f"para {modalidad} alfa={alfa}"
            )
            continue

        db, dc = np.load(f_base), np.load(f_caida)
        pb, yb = db["probs"], db["labels"].astype(int)
        pc, yc = dc["probs"], dc["labels"].astype(int)
        if len(pb) != len(pc):
            print(
                f"[AVISO] {modalidad} alfa={alfa}: tamaños de test distintos ({len(pb)} vs {len(pc)}) "
                f"-- se omite la comparación directa de línea base en el mismo split."
            )
            continue

        idx_val, idx_test = dividir_val_test(len(pc))
        u, adopta, ba_val_05, rec_val_05 = elegir_umbral(pc[idx_val], yc[idx_val])

        caida_05 = metricas(pc[idx_test], yc[idx_test], 0.5)
        caida_u = metricas(pc[idx_test], yc[idx_test], u)
        base_05 = metricas(
            pb[idx_test], yb[idx_test], 0.5
        )  # Mismo split de test -> comparación justa

        filas.append(
            {
                "modalidad": modalidad,
                "alfa": alfa,
                "n_val": len(idx_val),
                "n_test": len(idx_test),
                "umbral_elegido_en_val": u,
                "se_adopta": adopta,
                "base_test_ba_0.5": base_05["ba"],
                "base_test_recall1_0.5": base_05["recall1"],
                "caida_test_ba_0.5": caida_05["ba"],
                "caida_test_recall1_0.5": caida_05["recall1"],
                "caida_test_ba_con_umbral": caida_u["ba"],
                "caida_test_recall1_con_umbral": caida_u["recall1"],
                "recupera_recall_de_base": caida_u["recall1"]
                >= base_05["recall1"] - 0.02,  # Dentro de 2 pts
            }
        )

    if not filas:
        print("No hay pares línea base + caída disponibles todavía.")
        return
    tabla = pd.DataFrame(filas)
    pd.set_option("display.width", 160)
    print(f"Regla del umbral: {REGLA}\n" + tabla.to_string(index=False))
    if REGLA != "oficial":
        print("\n(regla de registro: no se sobrescribe el CSV publicado)")
        return
    tabla.to_csv(SALIDA / "recalibracion_umbral_caida.csv", index=False)
    print(f"\nGuardado: {SALIDA / 'recalibracion_umbral_caida.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regla", choices=["oficial", "selectiva"], default="oficial")
    REGLA = ap.parse_args().regla
    main()
