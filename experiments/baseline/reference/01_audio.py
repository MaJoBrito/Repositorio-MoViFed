"""Entrena la cabeza YAMNet con ventanas XD-Violence, sin datos recolectados."""

import ctypes

import numpy as np
import torch
from torch.utils.data import TensorDataset

import experiments.baseline.reference.comun as C

RONDAS = 50
CORRIDAS = ["audio_centralizado", "audio_fedavg", "audio_fedprox"]


def main():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    car = C.SALIDA / "audio"
    car.mkdir(parents=True, exist_ok=True)
    lg = car / "entrenamiento.log"
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ven = C.xd()
    A = torch.as_tensor(np.load(C.XD_LOCAL / "yamnet_ventanas.npy"))
    assert len(A) == len(ven)
    y = torch.as_tensor(ven.label.to_numpy(), dtype=torch.float32)
    tr = ven[ven.split == "train"]
    hogares = {
        int(h): TensorDataset(A[g.index.to_numpy()], y[g.index.to_numpy()])
        for h, g in tr.groupby("hogar")
    }
    iv, it = np.where(ven.split == "val")[0], np.where(ven.split == "test")[0]
    val = {"xd": (A[iv], ven.label.to_numpy()[iv])}
    fuentes = {"xd": (A[iv], ven.label.to_numpy()[iv], A[it], ven.label.to_numpy()[it])}
    C.log(
        f"Dispositivo {disp} | embeddings {tuple(A.shape)} | train {len(tr)} val {len(iv)} test {len(it)}",
        lg,
    )
    for n in CORRIDAS:
        if (car / f"{n}_metricas.csv").exists():
            C.log(f"{n}: ya terminada, se salta", lg)
            continue
        modelo, res = C.entrenar(n, "audio_xdv", hogares, val, n.split("_")[1], RONDAS, disp, lg)
        met = C.evaluar(n, modelo, fuentes, disp, car)
        C.guardar_resumen(car, n, modelo, res, met)
        r = met.set_index("tipo_umbral")
        C.log(
            f"{n}: TERMINADA. Ronda {res['ronda_elegida']} | XD AUC {r.loc['0.5', 'auc']:.3f} BA 0.5 {r.loc['0.5', 'ba']:.3f} "
            f"-> oficial {r.loc['oficial', 'ba']:.3f} (umbral {r.loc['oficial', 'umbral']})",
            lg,
        )


if __name__ == "__main__":
    main()
