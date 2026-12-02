"""Calcula métricas de la referencia fisiológica no federada a partir de sus predicciones OOF
externas.
"""

import pandas as pd

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

FISIO = DATA_ROOT / "senales_fisiologicas/modelos_y_features" / "SEÑALES_FISIO"
SALIDA = AQUI / "salida"


def main():
    df = pd.read_csv(FISIO / "probabilidades_riesgo_oof.csv")
    y = df.riesgo_bin_true.to_numpy()
    filas = []
    for modelo in ("logreg_tiny",):
        r = metricas_extendidas(
            df[f"proba_riesgo_{modelo}"].to_numpy(),
            y,
            nombre=f"fisio_standalone_{modelo}_umbral0.5",
        )
        guardar(r, SALIDA / "json")
        filas.append(r)
    # El umbral final guardado (0.6116) solo aplica al modelo seleccionado (logreg_tiny)
    r = metricas_extendidas(
        df["proba_riesgo_logreg_tiny"].to_numpy() >= df.umbral_seleccionado.to_numpy(),
        y,
        nombre="fisio_standalone_logreg_tiny_umbral_final_0.6116",
    )
    # Truco: al pasar ya la predicción binaria como "probabilidad" (0/1), AUC no aplica -> se recalcula aparte
    r["auc"] = metricas_extendidas(df["proba_riesgo_logreg_tiny"].to_numpy(), y)["auc"]
    guardar(r, SALIDA / "json")
    filas.append(r)

    tabla = pd.DataFrame(filas).drop(columns="matriz_confusion")
    tabla.to_csv(SALIDA / "01_fisio_standalone.csv", index=False)
    pd.set_option("display.width", 200)
    print(tabla.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
