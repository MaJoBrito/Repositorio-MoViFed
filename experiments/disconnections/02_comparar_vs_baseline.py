"""Compara corridas con desconexiones y sus referencias sin caídas sobre las mismas predicciones de
test.
"""

import json

import pandas as pd
import numpy as np

from movifed.paths import ROOT

AQUI = ROOT / "experiments/disconnections"
RAIZ = ROOT
BASELINE_DIR = RAIZ / "experiments/federated/audio_fisio" / "resultados"
SALIDA = AQUI / "salida"
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402


def nombre_baseline(cfg):
    mu = f"_mu{cfg['mu']:g}" if cfg["algoritmo"] == "fedprox" else ""
    return f"{cfg['modalidad']}_K{cfg['K']}_a{cfg['alfa']:g}_t0_r0_{cfg['algoritmo']}{mu}_R{cfg['rondas']}"


def main():
    filas = []
    for j in sorted(SALIDA.glob("*.json")):
        d = json.loads(j.read_text(encoding="utf-8"))
        cfg = d["config"]
        base_nombre = nombre_baseline(cfg)
        base_json = BASELINE_DIR / f"{base_nombre}.json"
        base_npz = BASELINE_DIR / f"{base_nombre}_probs_test.npz"
        if not base_json.exists() or not base_npz.exists():
            print(f"[saltado] no hay línea base para {j.name} (esperaba {base_nombre}.*)")
            continue

        npz_caida = np.load(j.with_name(j.stem + "_probs_test.npz"))
        m_caida = metricas_extendidas(npz_caida["probs"], npz_caida["labels"], j.stem)
        npz_base = np.load(base_npz)
        m_base = metricas_extendidas(npz_base["probs"], npz_base["labels"], base_nombre)

        frac = d["fraccion_rondas_caido_por_hogar"]
        rondas_sin_participantes = sum(
            1 for h in d["historial"] if h.get("ronda_sin_participantes")
        )

        filas.append(
            {
                "modalidad": cfg["modalidad"],
                "K": cfg["K"],
                "alfa": cfg["alfa"],
                "algoritmo": cfg["algoritmo"],
                "prob_caer": cfg["prob_caer"],
                "prob_volver": cfg["prob_volver"],
                "frac_rondas_caido_media": float(np.mean(list(frac.values()))),
                "rondas_sin_ningun_participante": rondas_sin_participantes,
                "ba_base": m_base["ba"],
                "ba_caida": m_caida["ba"],
                "delta_ba": m_caida["ba"] - m_base["ba"],
                "auc_base": m_base["auc"],
                "auc_caida": m_caida["auc"],
                "delta_auc": m_caida["auc"] - m_base["auc"],
                "recall1_base": m_base["recall_clase1"],
                "recall1_caida": m_caida["recall_clase1"],
                "delta_recall1": m_caida["recall_clase1"] - m_base["recall_clase1"],
                "recall0_base": m_base["recall_clase0"],
                "recall0_caida": m_caida["recall_clase0"],
                "delta_recall0": m_caida["recall_clase0"] - m_base["recall_clase0"],
                "archivo_caida": j.name,
                "archivo_base": base_json.name,
            }
        )

    if not filas:
        print(
            "No hay corridas con línea base disponible todavía. Corre primero 01_simulacion_caida_intermitente.py "
            "con alguna de las configuraciones del README (K10, t0, r0 -- así existe línea base en 6.)."
        )
        return
    tabla = pd.DataFrame(filas).sort_values(["modalidad", "alfa", "algoritmo"])
    tabla.to_csv(SALIDA / "comparacion_caida_intermitente.csv", index=False)
    print(tabla.to_string(index=False))
    print(f"\nGuardado: {SALIDA / 'comparacion_caida_intermitente.csv'}")


if __name__ == "__main__":
    main()
