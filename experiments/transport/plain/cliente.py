"""Cliente Flower para las pruebas locales de transporte del fisiológico base."""

import os
from pathlib import Path
from types import SimpleNamespace

import torch
from flwr.client import ClientApp
from flwr.common import Context

from movifed.paths import ROOT

AQUI = ROOT / "experiments/transport/plain"
# En modo despliegue `flwr run` empaqueta esta carpeta (FAB) y la instala en ~/.flwr/apps/..., así
# Que AQUI.parent ya no es la raíz del proyecto: la ruta llega por variable de entorno (la define
# Lanzar_local.ps1 / correr_prueba_red.ps1 y la heredan los SuperNodes). El respaldo sirve cuando
# Se importa directo desde el Drive (verificar_sin_red.py).
FEDERADO_DIR = Path(
    os.environ.get("MOVIFED_FEDERADO_DIR", ROOT / "experiments/federated/audio_fisio")
)
import movifed.federated.federado as F  # noqa: E402

_CACHE = {}  # Evita releer el CSV/la tabla en cada fit() de este proceso


def _datos(k):
    if k not in _CACHE:
        a = SimpleNamespace(
            modalidad="fisio",
            K=k,
            alfa=1.0,
            tasa=0.0,
            rep=0,
            max_ventanas_hogar=None,
            max_test=None,
            semilla=20260926,
        )
        _CACHE[k] = F.cargar_hogares(a)
    return _CACHE[k]


def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config.get("num-partitions", 3))
    hogares, test, media, desvio = _datos(num_partitions)
    nombres = sorted(hogares)
    hogar = nombres[partition_id % len(nombres)]
    cliente = F.ClienteHogar(hogar, hogares[hogar], "fisio", torch.device("cpu"), media, desvio)
    print(
        f"[ClientApp] partition-id={partition_id} -> hogar fisiológico {hogar} "
        f"({len(hogares[hogar])} ejemplos)",
        flush=True,
    )
    return cliente.to_client()


app = ClientApp(client_fn=client_fn)
