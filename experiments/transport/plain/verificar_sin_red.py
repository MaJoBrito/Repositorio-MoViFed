"""Comprueba las funciones cliente/servidor de Flower sin iniciar conexiones de red.

La prueba de fit requiere los datos externos del hogar.
"""

from flwr.common import Context, FitIns, GetParametersIns, RecordDict

import experiments.transport.plain.cliente as cliente
import experiments.transport.plain.servidor as servidor


def contexto(node_config, run_config):
    return Context(
        run_id=0, node_id=0, node_config=node_config, state=RecordDict(), run_config=run_config
    )


def main():
    print("Probando server_fn...")
    comp = servidor.server_fn(
        contexto({}, {"num-server-rounds": 2, "num-partitions": 3, "epocas-locales": 1})
    )
    config_ronda = comp.strategy.on_fit_config_fn(1) if comp.strategy.on_fit_config_fn else {}
    print(
        f"  estrategia: {type(comp.strategy).__name__}, rondas: {comp.config.num_rounds}, "
        f"config de fit por ronda: {config_ronda}"
    )

    print("Probando client_fn (get_parameters + fit) para partition-id 0, 1, 2...")
    for pid in range(3):
        c = cliente.client_fn(contexto({"partition-id": pid, "num-partitions": 3}, {}))
        res = c.get_parameters(GetParametersIns(config={}))
        fit = c.fit(FitIns(parameters=res.parameters, config=config_ronda))
        print(
            f"  partition-id={pid}: {len(res.parameters.tensors)} tensores, fit OK "
            f"(num_examples={fit.num_examples}, loss={fit.metrics['loss']:.4f})"
        )

    print(
        "\nOK -- la lógica de cliente.py y servidor.py funciona sin red. Falta probar con red real "
        "(ver README.md)."
    )


if __name__ == "__main__":
    main()
