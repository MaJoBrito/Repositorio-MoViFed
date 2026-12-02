"""Mide latencia y memoria del extractor YAMNet, separadas de la cabeza de clasificación PyTorch."""

import json
import os
import subprocess
import sys
import threading
import time

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/resource_profiling/device"
RAIZ = ROOT
YAMNET_DIR = (
    DATA_ROOT / "audio/xd_violence" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
)
N_AUDIO = 48000


def medir(hilos):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import gc
    import numpy as np
    import psutil
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")  # CPU, como en el resto del perfilado
    if hilos == 1:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    proc = psutil.Process()
    gc.collect()
    base = proc.memory_info().rss
    pico = [base]
    activo = threading.Event()
    activo.set()

    def muestrear():
        while activo.is_set():
            pico[0] = max(pico[0], proc.memory_info().rss)
            time.sleep(0.0005)

    hilo = threading.Thread(target=muestrear, daemon=True)
    hilo.start()
    yamnet = tf.saved_model.load(str(YAMNET_DIR))

    @tf.function(input_signature=[tf.TensorSpec([N_AUDIO], tf.float32)])
    def embedding(w):
        _, emb, _ = yamnet(w)
        return tf.reduce_mean(emb, axis=0)

    x = tf.constant(np.random.default_rng(0).uniform(-0.5, 0.5, N_AUDIO).astype(np.float32))
    tiempos = []
    for i in range(110):
        t = time.perf_counter()
        embedding(x).numpy()
        if i >= 10:
            tiempos.append((time.perf_counter() - t) * 1000)
    activo.clear()
    hilo.join()
    pico = max(pico[0], proc.memory_info().rss)
    tiempos.sort()
    # El SavedModel de TF-Hub no expone .variables: se cuentan desde su checkpoint
    n_param = int(
        sum(
            np.prod(forma)
            for nombre, forma in tf.train.list_variables(
                str(YAMNET_DIR / "variables" / "variables")
            )
            if nombre.endswith("VARIABLE_VALUE")
        )
    )
    tam = sum(
        f.stat().st_size for f in YAMNET_DIR.rglob("*") if f.is_file() and f.name != "desktop.ini"
    )
    print(
        "RESULTADO "
        + json.dumps(
            {
                "hilos": hilos if hilos == 1 else os.cpu_count(),
                "parametros": n_param,
                "tamano_MB": tam / 1e6,
                "latencia_ms_mediana": tiempos[len(tiempos) // 2],
                "latencia_ms_p95": tiempos[int(len(tiempos) * 0.95)],
                "ram_MB_modelo_e_inferencia": (pico - base) / 1e6,
                "ram_MB_proceso_total_pico": pico / 1e6,
                "tensorflow": tf.__version__,
            }
        ),
        flush=True,
    )


def main():
    res = {}
    for hilos in ("1", "todos"):
        r = subprocess.run(
            [sys.executable, __file__, "--uno", hilos], capture_output=True, text=True
        )
        linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
        if not linea:
            raise SystemExit(f"Error midiendo con {hilos} hilo(s):\n{r.stderr[-2000:]}")
        res[hilos] = json.loads(linea[0][len("RESULTADO ") :])
        f = res[hilos]
        print(
            f"YAMNet ({f['hilos']} hilo(s)): latencia mediana {f['latencia_ms_mediana']:.1f} ms "
            f"(p95 {f['latencia_ms_p95']:.1f}), RAM +{f['ram_MB_modelo_e_inferencia']:.0f} MB",
            flush=True,
        )

    # Nodo de audio completo = YAMNet + cabeza federada (la cabeza ya medida en perfilado_modelos.json)
    cabeza = next(
        m
        for m in json.loads(
            (AQUI / "resultados" / "perfilado_modelos.json").read_text(encoding="utf-8")
        )
        if m["modelo"] == "audio_xdv"
    )
    uno, todos = res["1"], res["todos"]
    salida = {
        "yamnet": {
            "descripcion": "YAMNet (TF-Hub yamnet/1, congelado) + media de embeddings, una ventana de 3 s",
            "parametros": uno["parametros"],
            "tamano_MB": uno["tamano_MB"],
            "latencia_ms_1hilo_mediana": uno["latencia_ms_mediana"],
            "latencia_ms_1hilo_p95": uno["latencia_ms_p95"],
            f"latencia_ms_{todos['hilos']}hilos_mediana": todos["latencia_ms_mediana"],
            f"latencia_ms_{todos['hilos']}hilos_p95": todos["latencia_ms_p95"],
            "ram_MB_modelo_e_inferencia_1hilo": uno["ram_MB_modelo_e_inferencia"],
            "ram_MB_proceso_total_pico_1hilo": uno["ram_MB_proceso_total_pico"],
            "tensorflow": uno["tensorflow"],
        },
        "nodo_audio_completo": {
            "descripcion": "YAMNet + cabeza YamnetHead federada (suma de ambos perfiles)",
            "parametros": uno["parametros"] + cabeza["parametros"],
            "tamano_MB": uno["tamano_MB"] + cabeza["tamano_MB"],
            "latencia_ms_1hilo_mediana": uno["latencia_ms_mediana"]
            + cabeza["latencia_ms_1hilo_mediana"],
            "ram_MB_modelo_e_inferencia": uno["ram_MB_modelo_e_inferencia"]
            + cabeza["ram_MB_modelo_e_inferencia"],
            "nota": "YAMNet corre en TensorFlow y la cabeza en PyTorch; en un despliegue real convendría un solo runtime",
        },
    }
    (AQUI / "resultados" / "perfilado_yamnet.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    n = salida["nodo_audio_completo"]
    print(
        f"\nNodo de audio completo: {n['parametros']:,} parámetros, {n['tamano_MB']:.2f} MB, "
        f"latencia 1 hilo {n['latencia_ms_1hilo_mediana']:.1f} ms, RAM +{n['ram_MB_modelo_e_inferencia']:.0f} MB"
    )
    print(f"Guardado: {AQUI / 'resultados' / 'perfilado_yamnet.json'}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--uno":
        medir(1 if sys.argv[2] == "1" else 0)
    else:
        main()
