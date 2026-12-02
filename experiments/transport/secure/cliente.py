"""Clientes Flower para transporte con TLS y autenticación.

El fisiológico entrena con sus datos. Audio y video perturban pesos para medir mensajes, sin
entrenar sus clasificadores.
"""

import importlib.util

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from movifed.paths import ROOT

RAIZ = ROOT
PESOS = {
    "audio": RAIZ / "experiments/baseline/reference/salida/audio/audio_fedavg.pt",
    "video": RAIZ / "experiments/baseline/reference/salida/pose/pose_fedavg.pt",
}
EJEMPLOS_RELLENO = 100  # Ejemplos de referencia para ponderar FedAvg en la prueba de transporte.
_CACHE = {}


def _fisio():
    if "fisio" not in _CACHE:
        ruta = ROOT / "experiments/transport/physiological/cliente.py"
        s = importlib.util.spec_from_file_location("cliente_fisio_51", ruta)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        _CACHE["fisio"] = m
    return _CACHE["fisio"]


class HogarFisio(NumPyClient):
    """Envuelve el ClienteHogar real y agrega la identidad del hogar a las métricas."""

    def __init__(self, interno, partition_id, hogar):
        self.interno, self.pid, self.hogar = interno, partition_id, hogar

    def get_parameters(self, config):
        return self.interno.get_parameters(config)

    def fit(self, parameters, config):
        params, n, met = self.interno.fit(parameters, config)
        met = dict(met or {})
        met.update(partition_id=self.pid, hogar=str(self.hogar))
        return params, n, met


class HogarTransporte(NumPyClient):
    """Cliente de medición que perturba pesos de audio/video sin entrenar el clasificador."""

    def __init__(self, modalidad, partition_id):
        if modalidad not in _CACHE:
            sd = torch.load(PESOS[modalidad], map_location="cpu", weights_only=True)
            _CACHE[modalidad] = [v.detach().cpu().numpy().astype(np.float32) for v in sd.values()]
        self.base, self.modalidad, self.pid = _CACHE[modalidad], modalidad, partition_id
        self.rng = np.random.default_rng(20260926 + partition_id)

    def get_parameters(self, config):
        return [a.copy() for a in self.base]

    def fit(self, parameters, config):
        nuevos = [
            (p + self.rng.normal(0, 1e-4, p.shape)).astype(np.float32) if p.dtype.kind == "f" else p
            for p in parameters
        ]
        return (
            nuevos,
            EJEMPLOS_RELLENO,
            {"partition_id": self.pid, "hogar": f"{self.modalidad}_{self.pid}"},
        )


def client_fn(context: Context):
    pid = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config.get("num-partitions", 3))
    modalidad = str(context.run_config.get("modalidad", "fisio"))
    if modalidad == "fisio":
        F = _fisio()
        hogares, media, desvio = F._datos(num_partitions)
        hogar = sorted(hogares)[pid % len(hogares)]
        interno = F._s29().FED.ClienteHogar(
            hogar, hogares[hogar], "fisio", torch.device("cpu"), media, desvio
        )
        print(
            f"[ClientApp] fisio partition-id={pid} -> hogar {hogar} ({len(hogares[hogar])} ejemplos)",
            flush=True,
        )
        return HogarFisio(interno, pid, hogar).to_client()
    if modalidad in PESOS:
        print(
            f"[ClientApp] {modalidad} partition-id={pid} (prueba de transporte con los pesos oficiales)",
            flush=True,
        )
        return HogarTransporte(modalidad, pid).to_client()
    raise ValueError(f"modalidad desconocida: {modalidad}")


app = ClientApp(client_fn=client_fn)
