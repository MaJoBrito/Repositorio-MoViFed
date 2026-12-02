"""Genera figuras comparativas a partir de las tablas de métricas disponibles."""

import matplotlib

from movifed.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = ROOT / "experiments/evaluation/metrics"
SALIDA = AQUI / "salida"
GRAFICOS = SALIDA / "graficos"
METRICAS = ["ba", "f1", "auc", "recall_clase1"]
ETIQUETAS = {
    "ba": "Balanced Accuracy",
    "f1": "F1",
    "auc": "AUC-ROC",
    "recall_clase1": "Recall (clase V/Riesgo)",
}


def cargar_todo():
    csvs = sorted(SALIDA.glob("0[1-4]_*.csv"))
    if not csvs:
        raise SystemExit("No hay CSV de 01-04 todavía. Corre esos scripts primero.")
    return pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)


def grafico_barras(df, metrica, archivo):
    d = df.sort_values(metrica)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(d))))
    colores = [
        "#4C72B0" if "federado" in n or "simulacion" in n or "vc_" in n else "#DD8452"
        for n in d.nombre
    ]
    ax.barh(d.nombre, d[metrica], color=colores)
    for i, v in enumerate(d[metrica]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel(ETIQUETAS[metrica])
    ax.set_xlim(0, 1.05)
    ax.set_title(f"{ETIQUETAS[metrica]} -- todas las corridas calculadas hasta ahora", fontsize=10)
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def main():
    df = cargar_todo()
    GRAFICOS.mkdir(parents=True, exist_ok=True)
    for metrica in METRICAS:
        grafico_barras(df, metrica, GRAFICOS / f"comparacion_{metrica}.png")
    df.to_csv(SALIDA / "00_todas_las_metricas.csv", index=False)
    print(f"{len(df)} corridas graficadas. Guardado en {GRAFICOS}")
    print("\nResumen:")
    pd.set_option("display.width", 200)
    print(df[["nombre"] + METRICAS].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
