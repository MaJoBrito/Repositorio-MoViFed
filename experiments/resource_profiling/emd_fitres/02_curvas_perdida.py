"""Genera curvas de pérdida y AUC de validación por ronda a partir de los historiales."""

import json

import matplotlib

from movifed.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = ROOT / "experiments/resource_profiling/emd_fitres"
RAIZ = ROOT
SALIDA = AQUI / "salida"

CORRIDAS = {
    "Audio FedAvg (sm50), maestro": RAIZ
    / "experiments/baseline/maestro"
    / "salida"
    / "modelos"
    / "audio_fedavg_sm50.json",
    "Audio Centralizado (sm20), maestro": RAIZ
    / "experiments/baseline/maestro"
    / "salida"
    / "modelos"
    / "audio_centralizado_sm20.json",
    "Pose FedAvg (sm20, 300R), esqueletos": RAIZ
    / "experiments/baseline/pose"
    / "salida"
    / "modelos"
    / "pose_fedavg_sm20_R300.json",
    "Pose Centralizado (sm20), esqueletos": RAIZ
    / "experiments/baseline/pose"
    / "salida"
    / "modelos"
    / "pose_centralizado_sm20.json",
}


def main():
    SALIDA.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tablas = []
    for nombre, ruta in CORRIDAS.items():
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        d = json.loads(ruta.read_text(encoding="utf-8"))
        h = pd.DataFrame(d["historial"])
        h["corrida"] = nombre
        tablas.append(h)
        ronda_elegida = d.get("ronda_elegida")
        axes[0].plot(h.ronda, h.perdida_local_media, label=nombre, linewidth=1.3)
        axes[1].plot(h.ronda, h.auc_val_previa, linewidth=1.3, label=f"{nombre} (val previa)")
        if ronda_elegida is not None:
            fila = h[h.ronda == ronda_elegida]
            if not fila.empty:
                axes[1].scatter(
                    ronda_elegida, fila.auc_val_previa.iloc[0], marker="*", s=90, zorder=5
                )

    axes[0].set_xlabel("Ronda")
    axes[0].set_ylabel("Pérdida local media (entrenamiento)")
    axes[0].set_title("Curva de pérdida")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Ronda")
    axes[1].set_ylabel("AUC en val (previa)")
    axes[1].set_title("Convergencia ( = ronda elegida por val)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "graficos" / "curva_perdida_maestro_esqueletos.png", dpi=150)
    plt.close(fig)

    pd.concat(tablas, ignore_index=True).to_csv(
        SALIDA / "historial_rondas_maestro_esqueletos.csv", index=False
    )
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
