"""Servidor Flower con agregación FedAvg para las pruebas locales de transporte."""

from flwr.common import Context
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg


def server_fn(context: Context) -> ServerAppComponents:
    num_rounds = int(context.run_config.get("num-server-rounds", 5))
    num_partitions = int(context.run_config.get("num-partitions", 3))
    epocas_locales = int(context.run_config.get("epocas-locales", 1))
    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,  # Evaluación centralizada no es el punto de esta prueba
        min_fit_clients=num_partitions,
        min_available_clients=num_partitions,
        # `ClienteHogar.fit()` de federado.py exige "epocas_locales" en el config de cada ronda
        # (en la simulación se lo pasa federado.py a mano; aquí tiene que viajar en el FitIns)
        on_fit_config_fn=lambda ronda: {"epocas_locales": epocas_locales},
    )
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=num_rounds))


app = ServerApp(server_fn=server_fn)
