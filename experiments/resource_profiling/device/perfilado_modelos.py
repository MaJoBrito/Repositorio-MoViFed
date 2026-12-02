"""Mide tamaño, latencia de inferencia y memoria de los clasificadores en subprocesos aislados."""

import io
import json
import subprocess
import sys
import time

from movifed.paths import ROOT

AQUI = ROOT / "experiments/resource_profiling/device"
RAIZ = ROOT
FED = RAIZ / "experiments/federated/audio_fisio"
RES = FED / "resultados"

MODELOS = {
    # Nombre: (descripción, forma de la entrada de UNA ventana, checkpoint)
    "audio_xdv": (
        "Cabeza YamnetHead (audio_xdv, federado; SIN YAMNet)",
        (1, 1024),
        RES / "audio_xdv_K10_a100_t0_r0_fedavg_R50_modelo_global.pt",
    ),
    "fisio": ("Regresión logística (fisiológico, federado)", (1, 11), None),
}


def medir(nombre):
    import psutil
    import torch

    proc = psutil.Process()
    from movifed.federated.modelos import crear_modelo
    import gc
    import threading

    gc.collect()
    base = proc.memory_info().rss  # Línea base: librerías ya importadas
    pico = [base]
    activo = threading.Event()
    activo.set()

    def muestrear():  # El pico del SO incluiría el de las importaciones
        while activo.is_set():
            pico[0] = max(pico[0], proc.memory_info().rss)
            time.sleep(0.0005)

    hilo = threading.Thread(target=muestrear, daemon=True)
    hilo.start()
    desc, forma, ckpt = MODELOS[nombre]
    if nombre == "fisio":
        modelo = crear_modelo("fisio", [0.0] * 11, [1.0] * 11)
    else:
        modelo = crear_modelo(nombre)
        modelo.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    modelo.eval()
    n_param = sum(p.numel() for p in modelo.parameters())
    buf = io.BytesIO()
    torch.save(modelo.state_dict(), buf)
    x = torch.randn(*forma)
    out = {
        "modelo": nombre,
        "descripcion": desc,
        "entrada": list(forma),
        "parametros": n_param,
        "tamano_MB": buf.getbuffer().nbytes / 1e6,
    }
    for hilos in (1, torch.get_num_threads()):
        torch.set_num_threads(hilos)
        tiempos = []
        with torch.inference_mode():
            for i in range(110):
                t = time.perf_counter()
                modelo(x)
                if i >= 10:
                    tiempos.append((time.perf_counter() - t) * 1000)
        tiempos.sort()
        clave = "1hilo" if hilos == 1 else f"{hilos}hilos"
        out[f"latencia_ms_{clave}_mediana"] = tiempos[len(tiempos) // 2]
        out[f"latencia_ms_{clave}_p95"] = tiempos[int(len(tiempos) * 0.95)]
    activo.clear()
    hilo.join()
    pico = max(pico[0], proc.memory_info().rss)
    out["ram_MB_modelo_e_inferencia"] = (pico - base) / 1e6
    out["ram_MB_proceso_total_pico"] = pico / 1e6
    print("RESULTADO " + json.dumps(out), flush=True)


def main():
    filas = []
    for nombre in MODELOS:
        r = subprocess.run(
            [sys.executable, __file__, "--uno", nombre], capture_output=True, text=True
        )
        linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
        if not linea:
            print(f"{nombre}: ERROR\n{r.stderr[-1500:]}")
            continue
        filas.append(json.loads(linea[0][len("RESULTADO ") :]))
        f = filas[-1]
        print(
            f"{f['descripcion']}: {f['parametros']:,} parámetros, {f['tamano_MB']:.3f} MB, "
            f"latencia 1 hilo {f['latencia_ms_1hilo_mediana']:.2f} ms, RAM +{f['ram_MB_modelo_e_inferencia']:.1f} MB",
            flush=True,
        )
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / "perfilado_modelos.json").write_text(
        json.dumps(filas, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Guardado: {AQUI / 'resultados' / 'perfilado_modelos.json'}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--uno":
        medir(sys.argv[2])
    else:
        main()
