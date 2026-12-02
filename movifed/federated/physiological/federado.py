"""Motor fisiológico de referencia.

El orden de DataLoader y las evaluaciones intermedias se conserva porque afecta al estado
aleatorio y al barajado de las rondas siguientes.
"""

import numpy as np
import torch
import torch.nn as nn
from flwr.client import NumPyClient
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from movifed.paths import ROOT
from movifed.federated.physiological.modelos import (
    cargar_parametros,
    crear_modelo,
    obtener_parametros,
)

AQUI = ROOT / "movifed/federated/physiological"
SALIDA = AQUI / "resultados"
LOTE = {"audio": 32, "video": 6, "fisio": 64}  # mismos lotes que el entrenamiento final
LR = {"audio": 1e-3, "video": 1e-3, "fisio": 1e-2}
WEIGHT_DECAY = {"audio": 0.0, "video": 1e-4, "fisio": 0.0}


class ClienteHogar(NumPyClient):
    """Un hogar: entrena localmente el modelo de su modalidad y devuelve pesos + nº de ejemplos."""

    def __init__(
        self, hogar, dataset, modalidad, dispositivo, media=None, desvio=None, num_workers=0
    ):
        self.hogar, self.dataset, self.modalidad, self.num_workers = (
            hogar,
            dataset,
            modalidad,
            num_workers,
        )
        self.dispositivo = dispositivo
        self.modelo = crear_modelo(modalidad, media, desvio).to(dispositivo)

    def get_parameters(self, config):
        return obtener_parametros(self.modelo)

    def fit(self, parameters, config):
        cargar_parametros(self.modelo, parameters)
        self.modelo.train()
        lote = LOTE[self.modalidad]
        loader = DataLoader(
            self.dataset,
            batch_size=lote,
            shuffle=True,
            drop_last=len(self.dataset) > lote,  # BatchNorm exige >= 2 por lote
            num_workers=self.num_workers,
        )
        opt = torch.optim.Adam(
            self.modelo.parameters(),
            lr=LR[self.modalidad],
            weight_decay=WEIGHT_DECAY[self.modalidad],
        )
        global_ref = [p.detach().clone() for p in self.modelo.parameters()]
        mu, bce, perdida_tot, n_lotes = float(config.get("mu", 0.0)), nn.BCEWithLogitsLoss(), 0.0, 0
        for _ in range(int(config["epocas_locales"])):
            for x, y in loader:
                if len(y) < 2:
                    continue
                x, y = x.to(self.dispositivo), y.to(self.dispositivo)
                loss = bce(self.modelo(x).squeeze(1), y)
                opt.zero_grad()
                loss.backward()
                if mu > 0:  # FedProx: gradiente de (mu/2)||w - w_global||^2
                    with torch.no_grad():
                        grads = [p.grad for p in self.modelo.parameters()]
                        torch._foreach_add_(
                            grads,
                            torch._foreach_sub(list(self.modelo.parameters()), global_ref),
                            alpha=mu,
                        )
                opt.step()
                perdida_tot += loss.item()
                n_lotes += 1
        return (
            obtener_parametros(self.modelo),
            len(self.dataset),
            {"loss": perdida_tot / max(n_lotes, 1)},
        )


@torch.no_grad()
def evaluar(modelo, dataset_test, dispositivo, lote, num_workers=0):
    modelo.eval()
    probs, labels = [], []
    for x, y in DataLoader(dataset_test, batch_size=lote, num_workers=num_workers):
        probs.append(torch.sigmoid(modelo(x.to(dispositivo))).squeeze(1).cpu().numpy())
        labels.append(y.numpy())
    p, y = np.concatenate(probs), np.concatenate(labels).astype(int)
    pred = (p > 0.5).astype(int)
    m = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "auc_roc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
    }
    return m, p, y


__all__ = [
    "ClienteHogar",
    "evaluar",
    "aggregate",
    "crear_modelo",
    "cargar_parametros",
    "obtener_parametros",
    "LOTE",
]
