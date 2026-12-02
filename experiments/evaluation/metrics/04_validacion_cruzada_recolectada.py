"""Resume métricas de audio, pose y fusión en la validación por personas."""

import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

VC = RAIZ / "experiments/evaluation/people" / "salida"
SALIDA = AQUI / "salida"


def main():
    pred = pd.read_csv(VC / "predicciones_recolectadas.csv")
    test = pred[pred.split == "test"]
    filas = []
    for mod in ("audio", "pose"):
        for alg in ("fedavg", "fedprox", "centralizado"):
            g = test[(test.modalidad == mod) & (test.algoritmo == alg)]
            if g.empty:
                continue
            r = metricas_extendidas(
                g.p.to_numpy(), g.y.to_numpy(), nombre=f"vc_recolectado_{mod}_{alg}"
            )
            guardar(r, SALIDA / "json")
            filas.append(r)

    tabla = pd.DataFrame(filas).drop(columns="matriz_confusion")
    tabla.to_csv(SALIDA / "04_validacion_cruzada_recolectada.csv", index=False)
    pd.set_option("display.width", 200)
    print(tabla.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")
    print("\nNOTA: la fusión pose+audio y los 50 modelos locales por hogar de 12. NO guardaron sus")
    print("predicciones crudas recolectadas de la misma forma -- quedan para el script 08 (GPU).")


if __name__ == "__main__":
    main()
