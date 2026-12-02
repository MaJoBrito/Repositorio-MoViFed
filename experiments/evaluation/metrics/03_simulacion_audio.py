"""Calcula métricas del audio YAMNet en la simulación federada base."""

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

RES = RAIZ / "experiments/federated/audio_fisio" / "resultados"
SALIDA = AQUI / "salida"

CORRIDAS = {
    "audio_simulacion_centralizado_casi_IID": "audio_xdv_K10_a100_t0_r0_centralizado_R50",
    "audio_simulacion_fedavg_casi_IID": "audio_xdv_K10_a100_t0_r0_fedavg_R50",
    "audio_simulacion_fedprox_casi_IID": "audio_xdv_K10_a100_t0_r0_fedprox_mu0.01_R50",
}


def main():
    filas = []
    for nombre, corrida in CORRIDAS.items():
        ruta = RES / f"{corrida}_probs_test.npz"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        z = np.load(ruta)
        r = metricas_extendidas(z["probs"], z["labels"], nombre=nombre)
        guardar(r, SALIDA / "json")
        filas.append(r)

    tabla = pd.DataFrame(filas).drop(columns="matriz_confusion")
    tabla.to_csv(SALIDA / "03_simulacion_audio.csv", index=False)
    pd.set_option("display.width", 220)
    print(tabla.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
