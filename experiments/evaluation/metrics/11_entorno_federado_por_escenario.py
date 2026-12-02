"""Relaciona las métricas por clase con el escenario federado y la heterogeneidad de sus hogares."""

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402

RES = RAIZ / "experiments/federated/audio_fisio" / "resultados"
COMP = RAIZ / "experiments/resource_profiling/device" / "resultados"
SALIDA = AQUI / "salida"


def main():
    base = pd.read_csv(COMP / "metricas_globales_por_corrida.csv")
    emd = pd.read_csv(COMP / "emd_por_particion.csv")

    filas = []
    for _, r in base.iterrows():
        ruta = RES / f"{r.corrida}_probs_test.npz"
        z = np.load(ruta)
        m = metricas_extendidas(z["probs"], z["labels"], nombre=r.corrida)
        m.pop("matriz_confusion")
        m.pop("nombre")
        filas.append({**r.to_dict(), **m})

    tabla = pd.DataFrame(filas)
    # Ba/f1/auc ya venían en 'base' (sin sufijo) -- metricas_extendidas los recalcula igual,
    # Se verifican abajo y se descartan los duplicados para no confundir.
    tabla = tabla.loc[:, ~tabla.columns.duplicated()]
    tabla = tabla.merge(emd, on=["modalidad", "K", "alfa"], how="left")
    tabla.to_csv(SALIDA / "11_entorno_federado_por_escenario.csv", index=False)

    # Las métricas recalculadas deben coincidir con las tablas de referencia.
    dif_ba = (tabla.ba - tabla.BA).abs().max()
    dif_f1 = (tabla.f1 - tabla.F1).abs().max()
    dif_auc = (tabla.auc - tabla.AUC).abs().max()
    print(
        f"Verificación: diferencia máxima BA={dif_ba:.4f} F1={dif_f1:.4f} AUC={dif_auc:.4f} "
        f"(debe ser ~0.0 salvo redondeo)"
    )
    if max(dif_ba, dif_f1, dif_auc) > 0.01:
        print("ERROR: no coincide con lo ya publicado -- revisar antes de usar estos números.")

    pd.set_option("display.width", 220)
    cols = [
        "modalidad",
        "K",
        "alfa",
        "tasa",
        "algoritmo",
        "final_accuracy",
        "ba",
        "f1",
        "auc",
        "perdida_local_final",
        "EMD_medio",
        "recall_clase0",
        "recall_clase1",
        "precision_clase0",
        "precision_clase1",
    ]
    # Resumen: casi-IID (alfa=100 o no aplica), hogares completos (tasa=0)
    resumen = tabla[(tabla.alfa.isin([100.0])) | (tabla.modalidad == "fisio")]
    resumen = resumen[resumen.tasa == 0]
    print("\n=== Resumen casi-IID, hogares completos (una fila por modalidad/algoritmo) ===")
    print(resumen[[c for c in cols if c in resumen]].round(3).to_string(index=False))
    print(f"\n{len(tabla)} corridas con métricas por clase. Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
