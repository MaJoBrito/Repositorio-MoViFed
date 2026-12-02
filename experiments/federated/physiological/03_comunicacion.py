"""Inspecciona los mensajes FitRes y estima los bytes intercambiados por las variantes
fisiológicas.
"""

import importlib.util
import json

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/federated/physiological"
_spec = importlib.util.spec_from_file_location(
    "s29", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py"
)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
M1, D, FED = S.M1, S.D, S.FED
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters  # noqa: E402
from flwr.common.serde import fit_res_to_proto  # noqa: E402

SALIDA = AQUI / "salida"


def main():
    registros, filas = [], []
    for nombre, (tabla, cols, etq) in S.tablas().items():
        man = pd.read_csv(D.MANIFIESTOS / "fisio_K10.csv")
        man = man[~man.actor_id.isin(S.ACTORES_VAL)]
        entren = tabla[tabla.actor_id.isin(man.actor_id)]
        media, desvio = entren[cols].mean().values, entren[cols].std().values
        hog = {h: tabla[tabla.actor_id.isin(g.actor_id)] for h, g in man.groupby("hogar")}
        h, t = min(
            ((h, t) for h, t in hog.items() if len(t) >= FED.LOTE["fisio"]),
            key=lambda kv: len(kv[1]),
        )
        ds = D.TablaFisio(t[cols].values, t[etq].values)
        torch.manual_seed(S.SEMILLA)
        cli = FED.ClienteHogar(h, ds, "fisio", torch.device("cpu"), media, desvio)
        params, n, metricas = cli.fit(
            FED.obtener_parametros(cli.modelo), {"epocas_locales": 1, "mu": 0.0}
        )
        sd = cli.modelo.state_dict()
        chequeos = {
            "solo_lista_de_ndarrays": isinstance(params, list)
            and all(isinstance(p, np.ndarray) for p in params),
            "mismos_tensores_que_state_dict": len(params) == len(sd)
            and all(tuple(p.shape) == tuple(v.shape) for p, v in zip(params, sd.values())),
            "num_ejemplos_es_entero": isinstance(n, int) and n == len(ds),
            "metricas_solo_perdida_escalar": set(metricas) == {"loss"}
            and np.isscalar(metricas["loss"]),
        }
        p = ndarrays_to_parameters(params)
        bytes_pesos = sum(len(x) for x in p.tensors)
        bytes_msg = fit_res_to_proto(
            FitRes(
                status=Status(code=Code.OK, message="ok"),
                parameters=p,
                num_examples=n,
                metrics=metricas,
            )
        ).ByteSize()
        chequeos["mensaje_sin_espacio_para_datos"] = bytes_msg - bytes_pesos < 1024
        entrenables = sum(x.numel() for x in cli.modelo.parameters())
        reg = {
            "variante": nombre,
            "entradas": len(cols),
            "hogar": int(h),
            "frases_del_hogar": len(ds),
            "parametros_entrenables": int(entrenables),
            "tensores_enviados": [
                {"nombre": k, "forma": list(v.shape), "dtype": str(a.dtype), "bytes": int(a.nbytes)}
                for (k, v), a in zip(sd.items(), params)
            ],
            "valores_enviados": int(sum(a.size for a in params)),
            "bytes_actualizacion_float32": int(sum(a.nbytes for a in params)),
            "bytes_pesos_serializados": bytes_pesos,
            "bytes_mensaje_FitRes_protobuf": bytes_msg,
            "cabecera_bytes": bytes_msg - bytes_pesos,
            "bytes_datos_del_hogar_cota_inferior": len(ds) * len(cols) * 4,
            "bytes_por_ronda_K10_10_hogares": 10 * 2 * bytes_msg,
            "bytes_por_ronda_K10_8_hogares_que_entrenan": 8 * 2 * bytes_msg,
            "bytes_50_rondas_10_hogares": 50 * 10 * 2 * bytes_msg,
            "chequeos": chequeos,
            "verificado": all(chequeos.values()),
        }
        registros.append(reg)
        filas.append({k: v for k, v in reg.items() if k not in ("tensores_enviados", "chequeos")})
        print(
            json.dumps(
                {k: v for k, v in reg.items() if k != "tensores_enviados"}, ensure_ascii=False
            ),
            flush=True,
        )
    (SALIDA / "comunicacion.json").write_text(
        json.dumps(registros, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(filas).to_csv(SALIDA / "comunicacion.csv", index=False)


if __name__ == "__main__":
    main()
