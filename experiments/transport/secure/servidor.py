"""Servidor FedAvg que registra rondas, respuestas y fallos de los clientes."""

import csv
import os
from datetime import datetime
from pathlib import Path

from flwr.common import Context
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

COLUMNAS = ["fecha", "hora", "tipo", "ronda", "nodo", "hogar", "detalle"]


class RegistroEventos:
    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        if not self.ruta.exists():
            with self.ruta.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(COLUMNAS)

    def __call__(self, tipo, ronda="", nodo="", hogar="", detalle=""):
        ahora = datetime.now()
        with self.ruta.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ahora.strftime("%Y-%m-%d"),
                    ahora.strftime("%H:%M:%S.%f")[:-3],
                    tipo,
                    ronda,
                    nodo,
                    hogar,
                    detalle,
                ]
            )


class FedAvgConRegistro(FedAvg):
    def __init__(self, registro, num_rounds, **kw):
        super().__init__(**kw)
        self.ev, self.num_rounds = registro, num_rounds
        self.conocidos = {}  # Hogar asociado a cada nodo que ha respondido.

    def initialize_parameters(self, client_manager):
        p = super().initialize_parameters(client_manager)
        self.ev(
            "parametros_iniciales",
            0,
            detalle="del servidor" if p is not None else "se piden a un nodo al azar",
        )
        return p

    def configure_fit(self, server_round, parameters, client_manager):
        instr = super().configure_fit(server_round, parameters, client_manager)
        self.ev(
            "inicio_ronda",
            server_round,
            detalle=f"nodos_disponibles={client_manager.num_available()}",
        )
        self._seleccionados = set()
        for cliente, _ in instr:
            self._seleccionados.add(cliente.cid)
            self.ev(
                "nodo_seleccionado", server_round, cliente.cid, self.conocidos.get(cliente.cid, "")
            )
        return instr

    def aggregate_fit(self, server_round, results, failures):
        respondieron = set()
        for cliente, res in results:
            hogar = str(res.metrics.get("hogar", res.metrics.get("partition_id", "")))
            self.conocidos[cliente.cid] = hogar
            respondieron.add(cliente.cid)
            nbytes = sum(len(t) for t in res.parameters.tensors)
            self.ev(
                "pesos_recibidos",
                server_round,
                cliente.cid,
                hogar,
                f"ejemplos={res.num_examples} bytes_pesos={nbytes}",
            )
        for f in failures:
            if isinstance(f, BaseException):
                self.ev("fallo_nodo", server_round, detalle=f"{type(f).__name__}: {f}")
            else:
                cliente, res = f
                self.ev(
                    "fallo_nodo",
                    server_round,
                    cliente.cid,
                    self.conocidos.get(cliente.cid, ""),
                    f"estado={res.status.code.name} {res.status.message}",
                )
        for cid, hogar in self.conocidos.items():
            if cid not in respondieron and cid not in getattr(self, "_seleccionados", set()):
                self.ev(
                    "nodo_desconectado",
                    server_round,
                    cid,
                    hogar,
                    "no estuvo disponible en esta ronda",
                )
        if not results:
            self.ev("ronda_sin_agregacion", server_round, detalle=f"fallos={len(failures)}")
        agregado = super().aggregate_fit(server_round, results, failures)
        if results:
            self.ev(
                "agregacion",
                server_round,
                detalle=f"resultados={len(results)} fallos={len(failures)}",
            )
        if server_round == self.num_rounds:
            self.ev(
                "fin_corrida", server_round, detalle=f"nodos_que_participaron={len(self.conocidos)}"
            )
        return agregado


def server_fn(context: Context) -> ServerAppComponents:
    num_rounds = int(context.run_config.get("num-server-rounds", 5))
    num_partitions = int(context.run_config.get("num-partitions", 3))
    epocas_locales = int(context.run_config.get("epocas-locales", 1))
    modalidad = str(context.run_config.get("modalidad", "fisio"))
    ev = RegistroEventos(os.environ.get("MOVIFED_EVENTOS", Path.cwd() / "eventos.csv"))
    ev(
        "inicio_corrida",
        detalle=f"modalidad={modalidad} rondas={num_rounds} nodos_esperados={num_partitions}",
    )
    strategy = FedAvgConRegistro(
        ev,
        num_rounds,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_partitions,
        min_available_clients=num_partitions,
        on_fit_config_fn=lambda ronda: {"epocas_locales": epocas_locales},
    )
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=num_rounds))


app = ServerApp(server_fn=server_fn)
