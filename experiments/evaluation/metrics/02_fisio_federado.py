"""Calcula métricas por clase de las corridas fisiológicas federadas."""

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

RES = RAIZ / "experiments/federated/audio_fisio" / "resultados"
SALIDA = AQUI / "salida"

# Las mismas corridas "casi-IID, hogares completos" que ya están en la matriz de resultados
# (ver experiments/resource_profiling/device/resultados/metricas_globales_por_corrida.csv).
CORRIDAS = {
    "fisio_federado_centralizado_casi_IID": "fisio_K10_a100_t0_r0_centralizado_R50",
    "fisio_federado_fedavg_casi_IID": "fisio_K10_a1_t0_r0_fedavg_R50",
    "fisio_federado_fedprox_casi_IID": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
}


def main():
    filas = []
    for nombre, corrida in CORRIDAS.items():
        ruta = RES / f"{corrida}_probs_test.npz"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        z = np.load(ruta)
        p, y = z["probs"], z["labels"]
        r = metricas_extendidas(p, y, nombre=nombre)
        guardar(r, SALIDA / "json")
        filas.append(r)

    if not filas:
        print(
            "No se encontró ningún *_probs_test.npz de fisio. Revisa experiments/federated/audio_fisio/resultados/."
        )
        return
    tabla = pd.DataFrame(filas).drop(columns="matriz_confusion")
    tabla.to_csv(SALIDA / "02_fisio_federado.csv", index=False)
    pd.set_option("display.width", 200)
    print(tabla.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
