"""Tabla fisiológica del motor de referencia, compartida por las corridas 3A/4A."""

import pandas as pd
import torch
from torch.utils.data import Dataset

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "movifed/federated/physiological"
RAIZ = ROOT
MANIFIESTOS = RAIZ / "experiments/preprocessing/homes/manifiestos"
import movifed.simulation.particiones_federadas as P  # noqa: E402

# Tabla por ventana con columnas: actor_id, las 11 features (FISIO_FEATURES) y riesgo_bin_true.
FISIO_FEATURES_CSV = (
    DATA_ROOT / "senales_fisiologicas/modelos_y_features/SEÑALES_FISIO/features_fisio.csv"
)
FISIO_FEATURES = [
    "eda_scl_mean",
    "eda_scl_slope",
    "eda_n_scr",
    "eda_scr_amp_mean",
    "eda_scr_amp_max",
    "eda_scr_latency",
    "ppg_hr_mean",
    "ppg_hr_max",
    "ppg_rmssd",
    "delta_eda_scl",
    "delta_ppg_hr",
]


def fisio_tabla():
    if not FISIO_FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"Falta {FISIO_FEATURES_CSV}: tabla por ventana con actor_id, las 11 features "
            f"{FISIO_FEATURES} y riesgo_bin_true. El repositorio solo tiene las probabilidades "
            f"out-of-fold, no las features, y sin ellas no se puede entrenar de forma federada."
        )
    return pd.read_csv(FISIO_FEATURES_CSV)


class TablaFisio(Dataset):
    def __init__(self, x, y):
        self.x, self.y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


__all__ = ["P", "MANIFIESTOS", "FISIO_FEATURES", "FISIO_FEATURES_CSV", "TablaFisio", "fisio_tabla"]
