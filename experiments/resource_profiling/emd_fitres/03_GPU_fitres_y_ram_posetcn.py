"""Inspecciona FitRes de PoseTCN y mide memoria del nodo YOLOv8n-pose/PoseTCN."""

import json
import subprocess
import sys

import numpy as np

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/resource_profiling/emd_fitres"
RAIZ = ROOT
SALIDA = AQUI / "salida"

BYTES_VENTANA_CRUDA_POSE = (
    2 * 17 * 3 * 4
)  # Cota superior: 2 personas x 17 keypoints x (x,y,conf) float32, por frame


def _verificar_entorno():
    movifed = CACHE_ROOT
    if not (movifed / "esqueletos" / "caracteristicas.npy").exists():
        print(
            f"Falta {movifed / 'esqueletos' / 'caracteristicas.npy'} -- correr en la máquina con GPU/caché."
        )
        sys.exit(1)


# 1. FitRes real de "pose"
def verificar_fitres_pose():
    import torch  # noqa: E402
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters  # noqa: E402
    from flwr.common.serde import fit_res_to_proto  # noqa: E402
    import experiments.evaluation.people.validacion_cruzada as VC  # noqa: E402
    import movifed.federated.federado as F  # noqa: E402
    from movifed.federated.modelos import obtener_parametros  # noqa: E402

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datos = VC.Datos()
    asign = json.loads(
        (RAIZ / "experiments/evaluation/people" / "salida" / "pliegues.json").read_text(
            encoding="utf-8"
        )
    )
    part = VC.particion(0, asign)  # Pliegue 0, solo para tener una partición real
    man = part["video"]
    tr = man[man.split == "train"]
    h, g = min(
        tr.groupby("hogar"), key=lambda kv: len(kv[1])
    )  # El hogar más chico, más rápido de probar
    x, y = datos.tensores("pose", g, espejo=True)
    from torch.utils.data import TensorDataset

    ds = TensorDataset(x, y)

    cli = F.ClienteHogar(h, ds, "pose", disp)
    params_globales = obtener_parametros(cli.modelo)
    params, n, metricas = cli.fit(params_globales, {"epocas_locales": 1, "mu": 0.0})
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
    bytes_pesos = sum(len(t) for t in p.tensors)
    fit_res = FitRes(
        status=Status(code=Code.OK, message="ok"), parameters=p, num_examples=n, metrics=metricas
    )
    bytes_mensaje = fit_res_to_proto(fit_res).ByteSize()
    bytes_datos_hogar = len(ds) * 45 * BYTES_VENTANA_CRUDA_POSE  # 45 frames por ventana
    chequeos["mensaje_sin_espacio_para_datos"] = bytes_mensaje - bytes_pesos < 1024
    registro = {
        "modalidad": "pose",
        "hogar": int(h),
        "ventanas_del_hogar": len(ds),
        "contenido_del_mensaje": {
            "parametros": [
                {"nombre": k, "forma": list(v.shape), "bytes": int(arr.nbytes)}
                for (k, v), arr in zip(sd.items(), params)
            ],
            "num_examples": n,
            "metrics": {k: float(v) for k, v in metricas.items()},
        },
        "bytes_pesos_serializados": bytes_pesos,
        "bytes_mensaje_FitRes_protobuf": bytes_mensaje,
        "cabecera_bytes": bytes_mensaje - bytes_pesos,
        "bytes_datos_crudos_del_hogar_cota_superior": bytes_datos_hogar,
        "nota": "la cota es sobre LA POSE del hogar (coordenadas), no sobre el video crudo, "
        "que ya no se procesa ni se guarda en este nodo -- ver privacidad por diseño",
        "chequeos": chequeos,
        "verificado": all(chequeos.values()),
    }
    print(
        f"[pose] {len(registro['contenido_del_mensaje']['parametros'])} tensores, "
        f"pesos {bytes_pesos:,} B, mensaje FitRes {bytes_mensaje:,} B (cabecera {bytes_mensaje - bytes_pesos} B) "
        f"| verificado: {registro['verificado']}"
    )
    for k, v in chequeos.items():
        print(f"     {'OK ' if v else 'FALLA'} {k}")
    (SALIDA / "registro_mensaje_pose.json").write_text(
        json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return registro


# 2. RAM del nodo completo
def _medir_ram_subproceso():
    import psutil
    import torch
    import movifed.modalities.video.esqueletos as E

    proc = psutil.Process()
    base = proc.memory_info().rss
    pico = [base]

    def muestrear():
        pico[0] = max(pico[0], proc.memory_info().rss)

    import logging

    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    from ultralytics import YOLO

    yolo = YOLO(str(E.YOLO_PESOS))
    muestrear()
    tcn = E.PoseTCN().eval()
    muestrear()

    img = (np.random.default_rng(0).random((640, 360, 3)) * 255).astype(np.uint8)
    x = torch.randn(1, E.FRAMES, E.num_caracteristicas())
    with torch.inference_mode():
        for _ in range(20):
            yolo.predict(img, imgsz=640, device="cpu", verbose=False)
            muestrear()
            tcn(x)
            muestrear()
    pico[0] = max(pico[0], proc.memory_info().rss)
    print(
        "RESULTADO "
        + json.dumps(
            {
                "ram_MB_nodo_completo": (pico[0] - base) / 1e6,
                "ram_MB_proceso_total_pico": pico[0] / 1e6,
            }
        )
    )


def medir_ram():
    r = subprocess.run([sys.executable, __file__, "--uno-ram"], capture_output=True, text=True)
    linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
    if not linea:
        raise SystemExit(r.stderr[-1500:])
    resultado = json.loads(linea[0][10:])
    print(
        f"RAM del nodo completo (YOLOv8n-pose + PoseTCN): +{resultado['ram_MB_nodo_completo']:.1f} MB"
    )
    (SALIDA / "ram_nodo_pose.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultado


def main():
    _verificar_entorno()
    SALIDA.mkdir(exist_ok=True)
    verificar_fitres_pose()
    medir_ram()
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    if "--uno-ram" in sys.argv:
        _medir_ram_subproceso()
    else:
        main()
