"""Mide latencia y memoria de los clasificadores fisiológicos con el protocolo de perfilado
controlado.
"""

import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime

from movifed.paths import ROOT

AQUI = ROOT / "experiments/federated/physiological"
RAIZ = ROOT
_spec = importlib.util.spec_from_file_location(
    "p22",
    (ROOT / "experiments/resource_profiling/controlled") / "perfilado_audio_fisio.py",
)
P22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P22)  # El perfilado se ejecuta en CPU.

CODIGO = ROOT / "movifed/federated/physiological"
MODELOS = {
    "1_oficial_6_11_entradas": (
        RAIZ
        / "experiments/federated/audio_fisio"
        / "resultados"
        / "fisio_K10_a1_t0_r0_fedavg_R50_modelo_global.pt",
        11,
    ),
    "3A_7_entradas": (
        AQUI / "salida" / "modelos" / "3A_sin_4_de_la_etiqueta__fisio_K10_a1_t0_r0_fedavg_R50.pt",
        7,
    ),
    "4A_8_entradas": (
        AQUI / "salida" / "modelos" / "4A_con_frases_sin_scr__fisio_K10_a1_t0_r0_fedavg_R50.pt",
        8,
    ),
}
REPETICIONES, PAUSA_S = 3, 20


def medir(nombre, ram, af):
    """Mide el modelo indicado con el número de entradas y la afinidad configurados."""
    import gc  # noqa: F401

    proc = P22._afinidad(af)
    import torch
    import movifed.federated.modelos as modelos  # noqa: F401

    leidos = {"torch_al_importar": torch.get_num_threads()}
    torch.set_num_threads(1)
    fin_ram = P22._muestreador(proc) if ram else None
    ruta, n = MODELOS[nombre]
    m = modelos.crear_modelo("fisio", [0.0] * n, [1.0] * n)
    m.load_state_dict(
        torch.load(ruta, map_location="cpu", weights_only=True)
    )  # Trae media y desvío entrenados
    m.eval()
    torch.manual_seed(0)
    x = torch.randn(1, n)
    tiempos = []
    with torch.inference_mode():
        for _ in range(P22.CAL):
            m(x)
        leidos["torch_antes"], leidos["hilos_so_proceso_antes"] = (
            torch.get_num_threads(),
            proc.num_threads(),
        )
        for _ in range(P22.MED):
            t = time.perf_counter()
            m(x)
            tiempos.append((time.perf_counter() - t) * 1000)
        leidos["torch_despues"], leidos["hilos_so_proceso_despues"] = (
            torch.get_num_threads(),
            proc.num_threads(),
        )
    out = {
        "modelo": nombre,
        "entradas": n,
        "parametros": sum(p.numel() for p in m.parameters()),
        "afinidad_pedida": af,
        "afinidad_leida": proc.cpu_affinity(),
        "torch": torch.__version__,
        "hilos_leidos": leidos,
        "latencia": P22._estadisticos(tiempos),
    }
    if ram:
        base, pico = fin_ram()
        out.update(
            {
                "ram_MB_linea_base": base / 1e6,
                "ram_MB_proceso_total_pico": pico / 1e6,
                "ram_MB_modelo_e_inferencia": (pico - base) / 1e6,
            }
        )
    else:
        out["crudos_ms"] = tiempos
    print("RESULTADO " + json.dumps(out), flush=True)


def _correr(*args):
    r = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True)
    linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
    return json.loads(linea[0][10:]) if linea else {"error": r.stderr[-2000:], "args": list(args)}


def condiciones():
    import psutil

    pys = [
        " ".join(p.info["cmdline"] or [])[-120:]
        for p in psutil.process_iter(["name", "cmdline"])
        if (p.info["name"] or "").lower() == "python.exe"
    ]
    return {"cpu_percent_2s": psutil.cpu_percent(interval=2), "procesos_python": pys}


def main():
    import numpy as np

    grupos = P22.tipos_de_nucleo()
    afin = {
        "1hilo_rendimiento": grupos["rendimiento"][:1],
        "1hilo_eficiencia": grupos["eficiencia"][:1],
        "1hilo_sin_afinidad": [],
    }
    filas, ram, cond = [], [], []
    for rep in range(1, REPETICIONES + 1):
        time.sleep(PAUSA_S)
        cond.append({"repeticion": rep, **condiciones()})
        for c, af in afin.items():
            for nombre in MODELOS:
                f = _correr("--medir", nombre, "0", json.dumps(af))
                f.update({"repeticion": rep, "condicion": c})
                filas.append(f)
                print(
                    f"[rep {rep}] {c:<20} {nombre:<24} {f.get('latencia', {}).get('mediana_ms', float('nan')):.4f} ms",
                    flush=True,
                )
        for nombre in MODELOS:
            f = _correr("--medir", nombre, "1", "[]")
            f.update({"repeticion": rep})
            ram.append(f)
            print(
                f"[rep {rep}] RAM {nombre:<24} +{f.get('ram_MB_modelo_e_inferencia', float('nan')):.2f} MB",
                flush=True,
            )
    resumen = {}
    for c in afin:
        for nombre in MODELOS:
            ok = [f for f in filas if f["condicion"] == c and f.get("modelo") == nombre]
            todos = np.concatenate([f["crudos_ms"] for f in ok])
            resumen[f"{nombre}|{c}"] = {
                "medianas_por_repeticion_ms": [f["latencia"]["mediana_ms"] for f in ok],
                "p95_por_repeticion_ms": [f["latencia"]["p95_ms"] for f in ok],
                "todas": P22._estadisticos(todos),
            }
    for nombre in MODELOS:
        ok = [f for f in ram if f.get("modelo") == nombre]
        resumen[f"ram|{nombre}"] = {
            k: [f[k] for f in ok]
            for k in (
                "ram_MB_modelo_e_inferencia",
                "ram_MB_linea_base",
                "ram_MB_proceso_total_pico",
            )
        }
    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    (AQUI / "salida").mkdir(exist_ok=True)
    (AQUI / "salida" / f"perfilado_{sello}.json").write_text(
        json.dumps(
            {
                "fecha": datetime.now().isoformat(timespec="seconds"),
                "modo": "protocolo fisiológico de referencia",
                "grupos_nucleos": grupos,
                "afinidades": afin,
                "protocolo": {
                    "calentamiento": P22.CAL,
                    "medidas": P22.MED,
                    "repeticiones": REPETICIONES,
                    "pausa_s": PAUSA_S,
                },
                "condiciones": cond,
                "resumen": resumen,
                "latencia": filas,
                "ram": ram,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Guardado: salida/perfilado_{sello}.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--medir":
        medir(sys.argv[2], sys.argv[3] == "1", json.loads(sys.argv[4]))
    else:
        main()
