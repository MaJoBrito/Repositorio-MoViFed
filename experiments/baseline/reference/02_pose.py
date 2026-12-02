"""Entrena PoseTCN con RWF-2000/RLVS y particiones agrupadas por fuente."""

import argparse
import ctypes

import numpy as np
import torch
from torch.utils.data import TensorDataset

import experiments.baseline.reference.comun as C

RONDAS = {"pose_fedavg": 300, "pose_fedprox": 300, "pose_centralizado": 50}
CORRIDAS = ["pose_fedavg", "pose_fedprox", "pose_centralizado"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corridas", nargs="+", default=CORRIDAS, choices=CORRIDAS)
    ap.add_argument(
        "--rondas", type=int, default=None, help="solo para pruebas; por defecto las de RONDAS"
    )
    ap.add_argument("--sufijo", default="")
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    car = C.SALIDA / "pose"
    car.mkdir(parents=True, exist_ok=True)
    lg = car / f"entrenamiento{a.sufijo}.log"
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xr, man = C.rwf()
    Xr = torch.as_tensor(Xr)  # Float16
    ven = C.xd()
    Xx = torch.as_tensor(np.load(C.XD_LOCAL / "pose_ventanas.npy"))  # Float16
    assert Xr.dtype == Xx.dtype == torch.float16 and len(Xx) == len(ven)
    yr, yx = man.etiqueta.to_numpy().astype(np.float32), ven.label.to_numpy().astype(np.float32)
    hogares = {}
    for h in range(C.K):
        ir = man[(man.split == "train") & (man.hogar == h)].fila.to_numpy()
        ix = ven[(ven.split == "train") & (ven.hogar == h)].index.to_numpy()
        x = torch.cat([Xr[ir], Xx[ix]])
        yy = torch.as_tensor(
            np.concatenate([yr[man[(man.split == "train") & (man.hogar == h)].index], yx[ix]])
        )
        hogares[h] = TensorDataset(
            torch.cat([x, E_espejar(x)]), torch.cat([yy, yy])
        )  # El aumento reproduce tensores(espejo=True) de la referencia PoseTCN.
    sel = lambda s: (
        Xr[man[man.split == s].fila.to_numpy()],
        man[man.split == s].etiqueta.to_numpy(),
    )  # noqa: E731
    selx = lambda s: (Xx[np.where(ven.split == s)[0]], ven[ven.split == s].label.to_numpy())  # noqa: E731
    val = {"rwf": sel("val"), "xd": selx("val")}
    fuentes = {"rwf": (*sel("val"), *sel("test")), "xd": (*selx("val"), *selx("test"))}
    C.log(
        f"Dispositivo {disp} | RWF {tuple(Xr.shape)} XD {tuple(Xx.shape)} | train con espejo por hogar "
        f"{ {h: len(d) for h, d in hogares.items()} } | val rwf {len(val['rwf'][1])} xd {len(val['xd'][1])}",
        lg,
    )
    for base in a.corridas:
        n = base + a.sufijo
        if (car / f"{n}_metricas.csv").exists():
            C.log(f"{n}: ya terminada, se salta", lg)
            continue
        modelo, res = C.entrenar(
            n, "pose", hogares, val, base.split("_")[1], a.rondas or RONDAS[base], disp, lg
        )
        met = C.evaluar(n, modelo, fuentes, disp, car)
        C.guardar_resumen(car, n, modelo, res, met)
        r = met.set_index(["test", "tipo_umbral"])
        C.log(
            f"{n}: TERMINADA. Ronda {res['ronda_elegida']} | AUC RWF {r.loc[('rwf', '0.5'), 'auc']:.3f} XD {r.loc[('xd', '0.5'), 'auc']:.3f}",
            lg,
        )


def E_espejar(x):
    """esqueletos.espejar por bloques (en float32 y de vuelta a float16: las operaciones son cambio de signo y
    permutación, exactas)."""
    out = torch.empty_like(x)
    for i in range(0, len(x), 8192):
        out[i : i + 8192] = C.E.espejar(x[i : i + 8192].float()).half()
    return out


if __name__ == "__main__":
    main()
