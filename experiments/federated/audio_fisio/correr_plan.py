"""Ejecuta los bloques federados definidos en configs.plan_experimentos.

Las corridas terminadas se omiten; --listar muestra el plan sin entrenar.
"""

import argparse
import gc
import os
import traceback
from pathlib import Path

import torch

import movifed.federated.federado as F
import configs.plan_experimentos as PLAN

# Parámetros del protocolo base de simulación.
RONDAS = 50
EPOCAS_LOCALES = 1
MU = 0.01  # FedProx, fijado a priori
SEMILLA = 20260926
ALGORITMO_BLOQUE2 = "fedavg"  # Algoritmo fijado para los escenarios de modalidades incompletas.

BLOQUES = {
    "bloque1": PLAN.bloque1,
    "bloque2": lambda: PLAN.bloque2(ALGORITMO_BLOQUE2),
    "bloque3": lambda: PLAN.bloque3(ALGORITMO_BLOQUE2),
    "sens_mu": PLAN.sensibilidad_mu,
}


def ejecutar(plan, etiqueta, salida, listar=False, num_workers_video=0):
    print(f"===== {etiqueta}: {len(plan)} corridas =====", flush=True)
    for i, r in enumerate(plan, 1):
        kw = dict(
            rondas=RONDAS, epocas_locales=EPOCAS_LOCALES, mu=MU, semilla=SEMILLA, salida=salida
        )
        kw.update(r)  # Una corrida puede sobrescribir mu (sensibilidad)
        if r["modalidad"] == "video":
            kw.update(eval_cada=5, num_workers=num_workers_video)
        a = F.args_desde(**kw)
        nombre = F.nombre_corrida(a)
        if (Path(salida) / f"{nombre}.json").exists():
            print(f"[{i}/{len(plan)}] ya existe, se salta: {nombre}")
            continue
        if listar:
            print(f"[{i}/{len(plan)}] PENDIENTE: {nombre}")
            continue
        if r["modalidad"] == "video" and not os.environ.get("MOVIFED_CACHE_VIDEO_LOCAL"):
            print(
                "   aviso: MOVIFED_CACHE_VIDEO_LOCAL no está definido; se leerá del almacenamiento externo."
            )
        print(f"[{i}/{len(plan)}] {nombre}", flush=True)
        try:
            F.correr(a)
        except FileNotFoundError as e:
            print("   OMITIDA (faltan datos):", str(e)[:300])
        except Exception as e:
            print("   ERROR:", type(e).__name__, str(e)[:300])
            traceback.print_exc()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("bloques", nargs="+", choices=list(BLOQUES))
    p.add_argument("--modalidades", nargs="+", choices=PLAN.MODALIDADES, default=None)
    p.add_argument("--salida", default=str(F.SALIDA))
    p.add_argument(
        "--listar", action="store_true", help="solo listar corridas pendientes, sin entrenar"
    )
    # En Windows los workers reimportan el módulo; el DataLoader se recrea por ronda y cliente.
    p.add_argument("--num_workers_video", type=int, default=0)
    a = p.parse_args()
    print(
        f"Dispositivo: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | "
        f"cache video: {os.environ.get('MOVIFED_CACHE_VIDEO_LOCAL', 'Drive')}",
        flush=True,
    )
    for b in a.bloques:
        plan = BLOQUES[b]()
        if a.modalidades:
            plan = [r for r in plan if r["modalidad"] in a.modalidades]
        ejecutar(plan, b, a.salida, a.listar, a.num_workers_video)


if (
    __name__ == "__main__"
):  # Necesario en Windows: los workers del DataLoader re-importan este módulo
    main()
