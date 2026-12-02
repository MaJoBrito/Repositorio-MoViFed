"""Inspecciona la estructura de FitRes y calcula tráfico y tiempos por ronda.

La inspección de mensajes no constituye una garantía de privacidad formal.
"""

import json
import os

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/resource_profiling/device"
FED = ROOT / "experiments/federated/audio_fisio"
os.environ.setdefault("MOVIFED_CACHE_VIDEO_LOCAL", str(CACHE_ROOT / "cache_video"))

from flwr.common import Code, FitRes, Status, ndarrays_to_parameters  # noqa: E402
from flwr.common.serde import fit_res_to_proto  # noqa: E402

import movifed.federated.datos_hogares as D  # noqa: E402
import movifed.federated.federado as F  # noqa: E402
from movifed.federated.modelos import obtener_parametros  # noqa: E402

SALIDA = AQUI / "resultados"
# Bytes de UNA ventana de datos crudos que habría que centralizar sin FL
BYTES_VENTANA_CRUDA = {
    "video": 45 * 224 * 224 * 3,  # Clip uint8 de 45 frames 224x224 RGB (el que usa el modelo)
    "audio_xdv": 3 * 16000 * 2,  # 3 s de audio a 16 kHz, PCM 16 bits
    "fisio": 11 * 4,  # 11 features float32 (cota INFERIOR: la señal EDA/PPG cruda pesa mucho más)
}


def hogares_k10(mod):
    """{hogar: Dataset} de K=10, alfa=1, hogares completos (lo mismo que usa federado.py)."""
    a = F.args_desde(modalidad=mod, K=10, alfa=1.0, tasa=0.0, rep=0)
    hog, _, media, desvio = F.cargar_hogares(a)
    return hog, media, desvio


def verificar(mod, disp):
    hog, media, desvio = hogares_k10(mod)
    h, ds = min(hog.items(), key=lambda kv: len(kv[1]))  # El hogar más chico (rápido)
    if mod == "video":  # Video: 60 ventanas bastan
        ds = D.VideoVentanas(ds.ventanas[:60], entrenamiento=True)
    cli = F.ClienteHogar(h, ds, mod, disp, media, desvio)
    global_params = obtener_parametros(cli.modelo)
    params, n, metricas = cli.fit(global_params, {"epocas_locales": 1, "mu": 0.0})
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
    bytes_datos_hogar = len(ds) * BYTES_VENTANA_CRUDA[mod]
    chequeos["mensaje_sin_espacio_para_datos"] = (
        bytes_mensaje - bytes_pesos < 1024
    )  # Cabecera < 1 KB
    registro = {
        "modalidad": mod,
        "hogar": int(h),
        "ventanas_del_hogar": len(ds),
        "contenido_del_mensaje": {
            "parametros": [
                {
                    "nombre": k,
                    "forma": list(v.shape),
                    "dtype": str(arr.dtype),
                    "bytes": int(arr.nbytes),
                }
                for (k, v), arr in zip(sd.items(), params)
            ],
            "num_examples": n,
            "metrics": {k: float(v) for k, v in metricas.items()},
        },
        "bytes_pesos_serializados": bytes_pesos,
        "bytes_mensaje_FitRes_protobuf": bytes_mensaje,
        "cabecera_bytes": bytes_mensaje - bytes_pesos,
        "bytes_datos_crudos_del_hogar": bytes_datos_hogar,
        "chequeos": chequeos,
        "verificado": all(chequeos.values()),
    }
    return registro


def ancho_de_banda(registros):
    """Tráfico por corrida a partir de los JSON reales de la simulación."""
    filas = []
    bytes_upd = {r["modalidad"]: r["bytes_mensaje_FitRes_protobuf"] for r in registros}
    for f in sorted(F.SALIDA.glob("*_R50.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        mod = c["modalidad"]
        if mod not in bytes_upd:
            continue
        part = len(r["hogares_participantes"])
        if c["algoritmo"] == "centralizado":
            continue
        por_ronda = part * 2 * bytes_upd[mod]  # Bajada del global + subida de la actualización
        ventanas = sum(r["ejemplos_por_hogar"].values())
        hist = r["historial"]
        seg_ronda = np.diff([0.0] + [h["segundos"] for h in hist])
        filas.append(
            dict(
                corrida=f.stem,
                modalidad=mod,
                K=c["K"],
                alfa=c["alfa"],
                tasa=c["tasa"],
                rep=c["rep"],
                algoritmo=c["algoritmo"],
                hogares=part,
                rondas=len(hist),
                MB_por_ronda=por_ronda / 1e6,
                MB_total=por_ronda * len(hist) / 1e6,
                MB_si_se_centralizaran_los_datos=ventanas * BYTES_VENTANA_CRUDA[mod] / 1e6,
                s_por_ronda=float(np.median(seg_ronda)),
                s_por_cliente_y_ronda=float(np.median(seg_ronda)) / part,
            )
        )
    return pd.DataFrame(filas)


def main():
    SALIDA.mkdir(exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    registros = []
    for mod in F.MODALIDADES:
        r = verificar(mod, disp)
        registros.append(r)
        print(
            f"[{mod}] {len(r['contenido_del_mensaje']['parametros'])} tensores, pesos {r['bytes_pesos_serializados']:,} B, "
            f"mensaje FitRes {r['bytes_mensaje_FitRes_protobuf']:,} B (cabecera {r['cabecera_bytes']} B) | "
            f"datos crudos del hogar {r['bytes_datos_crudos_del_hogar'] / 1e6:,.1f} MB | verificado: {r['verificado']}"
        )
        for k, v in r["chequeos"].items():
            print(f"     {'OK ' if v else 'FALLA'} {k}")
    (SALIDA / "registro_mensajes.json").write_text(
        json.dumps(registros, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    t = ancho_de_banda(registros)
    t.to_csv(SALIDA / "ancho_de_banda_por_corrida.csv", index=False)
    perf = {
        p["modelo"]: p
        for p in json.loads((SALIDA / "perfilado_modelos.json").read_text(encoding="utf-8"))
    }
    resumen = []
    for mod, g in t.groupby("modalidad"):
        b = g[(g.K == 10) & (g.tasa == 0)]
        fila = dict(
            modalidad=mod,
            KB_por_actualizacion=next(
                r["bytes_mensaje_FitRes_protobuf"] for r in registros if r["modalidad"] == mod
            )
            / 1e3,
            MB_por_ronda_K10=b.MB_por_ronda.median(),
            MB_por_corrida_K10=b.MB_total.median(),
            MB_datos_crudos_K10=b.MB_si_se_centralizaran_los_datos.median(),
            s_por_ronda_K10=b.s_por_ronda.median(),
            s_por_cliente_y_ronda_K10=b.s_por_cliente_y_ronda.median(),
            inferencia_ms_por_ventana_CPU_1hilo=perf[mod]["latencia_ms_1hilo_mediana"],
        )
        fila["reduccion_vs_centralizar"] = fila["MB_datos_crudos_K10"] / fila["MB_por_corrida_K10"]
        resumen.append(fila)
    r = pd.DataFrame(resumen)
    r.to_csv(SALIDA / "resumen_comunicacion.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nResumen (K=10, hogares completos, 50 rondas):")
    print(r.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
