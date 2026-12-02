"""Cliente Flower del fisiológico 3A con las particiones y el entrenamiento de referencia."""

import importlib.util

import pandas as pd
import torch
from flwr.client import ClientApp
from flwr.common import Context

from movifed.paths import ROOT

AQUI = ROOT / "experiments/transport/physiological"
RAIZ = ROOT
VARIANTE = "3A_sin_4_de_la_etiqueta"
_CACHE = {}


def _s29():
    if "s29" not in _CACHE:
        s = importlib.util.spec_from_file_location(
            "s29", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py"
        )
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        _CACHE["s29"] = m
    return _CACHE["s29"]


def _datos(k):
    if k not in _CACHE:
        S29 = _s29()
        tabla, cols, etq = S29.tablas()[VARIANTE]
        man = pd.read_csv(S29.D.MANIFIESTOS / f"fisio_K{k}.csv")
        man = man[~man.actor_id.isin(S29.ACTORES_VAL)]
        ent = tabla[tabla.actor_id.isin(man.actor_id)]
        media, desvio = ent[cols].mean().values, ent[cols].std().values
        hog = {}
        for h, g in man.groupby("hogar"):
            t = tabla[tabla.actor_id.isin(g.actor_id)]
            if len(t):
                hog[h] = S29.D.TablaFisio(t[cols].values, t[etq].values)
        _CACHE[k] = (hog, media, desvio)
    return _CACHE[k]


def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config.get("num-partitions", 3))
    hogares, media, desvio = _datos(num_partitions)
    nombres = sorted(hogares)
    hogar = nombres[partition_id % len(nombres)]
    cliente = _s29().FED.ClienteHogar(
        hogar, hogares[hogar], "fisio", torch.device("cpu"), media, desvio
    )
    print(
        f"[ClientApp] partition-id={partition_id} -> hogar fisiológico 3A {hogar} ({len(hogares[hogar])} ejemplos)",
        flush=True,
    )
    return cliente.to_client()


app = ClientApp(client_fn=client_fn)
