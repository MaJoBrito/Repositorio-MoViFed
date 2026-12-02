"""Compara el umbral 0.5 con el que maximiza la balanced accuracy de validación."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

VC = RAIZ / "experiments/evaluation/people" / "salida"
SALIDA = AQUI / "salida"


def umbral_optimo_ba(p_val, y_val, candidatos=None):
    """Umbral en [0.05, 0.95] que maximiza BA en val (grid fino, sin optimizar en test)."""
    candidatos = candidatos if candidatos is not None else np.linspace(0.05, 0.95, 181)
    bas = [balanced_accuracy_score(y_val, (p_val > u).astype(int)) for u in candidatos]
    return float(candidatos[int(np.argmax(bas))])


def main():
    pred = pd.read_csv(VC / "predicciones_recolectadas.csv")
    filas = []
    for mod in ("audio", "pose"):
        for alg in ("fedavg", "fedprox", "centralizado"):
            val = pred[(pred.modalidad == mod) & (pred.algoritmo == alg) & (pred.split == "val")]
            test = pred[(pred.modalidad == mod) & (pred.algoritmo == alg) & (pred.split == "test")]
            if val.empty or test.empty:
                continue
            u = umbral_optimo_ba(val.p.to_numpy(), val.y.to_numpy())

            r05 = metricas_extendidas(
                test.p.to_numpy(), test.y.to_numpy(), nombre=f"umbral0.5_{mod}_{alg}"
            )
            # Métricas con el umbral nuevo: se reutiliza metricas_extendidas pasando (p - u + 0.5)
            # Para que su comparación interna ">0.5" equivalga a "p > u" sin tocar su código.
            ru = metricas_extendidas(
                test.p.to_numpy() - u + 0.5,
                test.y.to_numpy(),
                nombre=f"umbral_optimo_val_{mod}_{alg}",
            )
            ru["umbral"] = round(u, 3)
            guardar(r05, SALIDA / "json")
            guardar(ru, SALIDA / "json")
            filas.append(
                {
                    "modalidad": mod,
                    "algoritmo": alg,
                    "umbral": 0.5,
                    **{k: r05[k] for k in ("ba", "f1", "recall_clase1", "precision_clase1")},
                }
            )
            filas.append(
                {
                    "modalidad": mod,
                    "algoritmo": alg,
                    "umbral": round(u, 3),
                    **{k: ru[k] for k in ("ba", "f1", "recall_clase1", "precision_clase1")},
                }
            )

    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "06_umbral_optimo_val.csv", index=False)
    pd.set_option("display.width", 200)
    piv = tabla.pivot_table(
        index=["modalidad", "algoritmo"],
        columns=tabla.umbral.apply(lambda u: "0.5" if u == 0.5 else "optimo"),
        values=["ba", "f1", "recall_clase1", "precision_clase1"],
    )
    print(piv.round(3).to_string())
    print(f"\nGuardado en {SALIDA}")
    print(
        "\nAUC no aparece porque no cambia con el umbral -- es la misma discriminación del modelo,"
    )
    print(
        "solo se movió la frontera de decisión. El umbral se eligió SOLO con val, nunca con test."
    )


if __name__ == "__main__":
    main()
