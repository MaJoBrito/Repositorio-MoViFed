"""Perfila audio y fisiología en subprocesos con afinidad e hilos controlados.

Distingue el extractor TensorFlow y la cabeza PyTorch; también mide la comunicación por tubería
entre ambos.
"""

import ctypes
import gc
import json
import os
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from movifed.paths import ROOT, DATA_ROOT, CACHE_ROOT

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

AQUI = ROOT / "experiments/resource_profiling/controlled"
MOVIFED = CACHE_ROOT
PY_TORCH = Path(os.environ.get("MOVIFED_PYTHON_TORCH", sys.executable))
PY_TF = Path(os.environ.get("MOVIFED_PYTHON_TF", sys.executable))
YAMNET_DIR = DATA_ROOT / "audio/xd_violence/tfhub_cache/9616fd04ec2360621642ef9455b84f4b668e219e"
PESOS = {
    "cabeza_audio": ROOT / "experiments/baseline/maestro/salida/modelos/audio_fedavg_sm50.pt",
    "fisio": ROOT
    / "experiments/federated/audio_fisio/resultados/fisio_K10_a1_t0_r0_fedavg_R50_modelo_global.pt",
}
CABEZA_NPZ = AQUI / "audio_fedavg_sm50_numpy.npz"
N_AUDIO, CAL, MED = 48000, 10, 100
PRUEBA = "--prueba" in sys.argv
REPETICIONES, PAUSA_S = (1, 1) if PRUEBA else (3, 20)


def _estadisticos(t):
    import numpy as np

    t = np.asarray(t)
    return {
        "n": int(t.size),
        "mediana_ms": float(np.median(t)),
        "p95_ms": float(np.percentile(t, 95)),
        "min_ms": float(t.min()),
        "max_ms": float(t.max()),
    }


def _afinidad(af):
    import psutil

    p = psutil.Process()
    if af:
        p.cpu_affinity(af)
    return p


def _muestreador(proc):
    gc.collect()
    base = proc.memory_info().rss
    pico, activo = [base], threading.Event()
    activo.set()

    def muestrear():
        while activo.is_set():
            pico[0] = max(pico[0], proc.memory_info().rss)
            time.sleep(0.0005)

    h = threading.Thread(target=muestrear, daemon=True)
    h.start()

    def fin():
        activo.clear()
        h.join()
        return base, max(pico[0], proc.memory_info().rss)

    return fin


# TensorFlow (venv_tf)
def _tf_un_hilo():
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    leidos = {
        "tf_intra_antes_de_fijar": tf.config.threading.get_intra_op_parallelism_threads(),
        "tf_inter_antes_de_fijar": tf.config.threading.get_inter_op_parallelism_threads(),
    }
    tf.config.threading.set_intra_op_parallelism_threads(
        1
    )  # Solo se puede antes de la primera operación
    tf.config.threading.set_inter_op_parallelism_threads(1)
    return tf, leidos


def _leer_tf(tf, proc, leidos, etiqueta):
    leidos[f"tf_intra_{etiqueta}"] = tf.config.threading.get_intra_op_parallelism_threads()
    leidos[f"tf_inter_{etiqueta}"] = tf.config.threading.get_inter_op_parallelism_threads()
    leidos[f"hilos_so_proceso_{etiqueta}"] = proc.num_threads()


def _yamnet(tf):
    import numpy as np

    yamnet = tf.saved_model.load(str(YAMNET_DIR))

    @tf.function(input_signature=[tf.TensorSpec([N_AUDIO], tf.float32)])
    def embedding(w):
        _, emb, _ = yamnet(w)
        return tf.reduce_mean(emb, axis=0)

    x = tf.constant(
        np.random.default_rng(0).uniform(-0.5, 0.5, N_AUDIO).astype(np.float32)
    )  # Misma entrada que experiments/resource_profiling/device/perfilado_yamnet.py
    return embedding, x


def medir_yamnet(af, modo):
    """modo: 'yamnet' | 'e2e_dos_procesos' | 'e2e_un_proceso_numpy' | 'ram'."""
    import numpy as np

    proc = _afinidad(af)
    tf, leidos = _tf_un_hilo()
    fin_ram = _muestreador(proc) if modo == "ram" else None
    embedding, x = _yamnet(tf)
    out = {"modo": modo, "afinidad_pedida": af, "tensorflow": tf.__version__}
    srv = None
    if modo == "e2e_dos_procesos":
        srv = subprocess.Popen(
            [str(PY_TORCH), __file__, "--servidor", json.dumps(af)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        out["servidor_inicio"] = json.loads(srv.stdout.readline())

        def paso():
            srv.stdin.write(embedding(x).numpy().astype(np.float32).tobytes())
            srv.stdin.flush()
            return struct.unpack("<f", srv.stdout.read(4))[0]
    elif modo == "e2e_un_proceso_numpy":
        w = np.load(CABEZA_NPZ)

        def paso():  # Dropout no actúa en inferencia
            h = np.maximum(embedding(x).numpy() @ w["w0"].T + w["b0"], 0)
            h = np.maximum(h @ w["w1"].T + w["b1"], 0)
            return float((h @ w["w2"].T + w["b2"])[0])
    else:

        def paso():
            return embedding(x).numpy()

    for _ in range(CAL):
        r = paso()
    _leer_tf(tf, proc, leidos, "antes")
    tiempos = []
    for _ in range(MED):
        t = time.perf_counter()
        r = paso()
        tiempos.append((time.perf_counter() - t) * 1000)
    _leer_tf(tf, proc, leidos, "despues")
    out.update(
        {
            "afinidad_leida": proc.cpu_affinity(),
            "hilos_leidos": leidos,
            "latencia": _estadisticos(tiempos),
            "crudos_ms": tiempos,
        }
    )
    if modo.startswith("e2e"):
        out["logit"] = float(r)
    if srv is not None:
        srv.stdin.close()
        out["servidor_fin"] = json.loads(srv.stdout.readline())
        srv.wait()
    if fin_ram:
        base, pico = fin_ram()
        out.update(
            {
                "ram_MB_linea_base": base / 1e6,
                "ram_MB_proceso_total_pico": pico / 1e6,
                "ram_MB_modelo_e_inferencia": (pico - base) / 1e6,
                "linea_base_incluye": "intérprete de Python + numpy + psutil + TensorFlow importado (sin el SavedModel de YAMNet)",
            }
        )
        out.pop("crudos_ms")
    print("RESULTADO " + json.dumps(out), flush=True)


# PyTorch (venv)
def _modelo_torch(nombre):
    import torch

    from movifed.federated.modelos import crear_modelo

    m = (
        crear_modelo("audio_xdv")
        if nombre == "cabeza_audio"
        else crear_modelo("fisio", [0.0] * 11, [1.0] * 11)
    )
    m.load_state_dict(
        torch.load(PESOS[nombre], map_location="cpu", weights_only=True)
    )  # En fisio trae media y desvío oficiales
    torch.manual_seed(0)
    return m.eval(), torch.randn(1, 1024 if nombre == "cabeza_audio" else 11)


def medir_torch(nombre, af, ram):
    proc = _afinidad(af)
    import torch

    import movifed.federated.modelos as modelos  # noqa: F401

    leidos = {"torch_al_importar": torch.get_num_threads()}
    torch.set_num_threads(1)
    fin_ram = _muestreador(proc) if ram else None
    m, x = _modelo_torch(nombre)
    tiempos = []
    with torch.inference_mode():
        for _ in range(CAL):
            m(x)
        leidos["torch_antes"], leidos["hilos_so_proceso_antes"] = (
            torch.get_num_threads(),
            proc.num_threads(),
        )
        for _ in range(MED):
            t = time.perf_counter()
            m(x)
            tiempos.append((time.perf_counter() - t) * 1000)
        leidos["torch_despues"], leidos["hilos_so_proceso_despues"] = (
            torch.get_num_threads(),
            proc.num_threads(),
        )
    out = {
        "modo": "ram" if ram else nombre,
        "modelo": nombre,
        "afinidad_pedida": af,
        "afinidad_leida": proc.cpu_affinity(),
        "torch": torch.__version__,
        "cuda_disponible": torch.cuda.is_available(),
        "parametros": sum(p.numel() for p in m.parameters()),
        "hilos_leidos": leidos,
        "latencia": _estadisticos(tiempos),
    }
    if ram:
        base, pico = fin_ram()
        out.update(
            {
                "ram_MB_linea_base": base / 1e6,
                "ram_MB_proceso_total_pico": pico / 1e6,
                "ram_MB_modelo_e_inferencia": (pico - base) / 1e6,
                "linea_base_incluye": "intérprete de Python + psutil + PyTorch + modelos.py importados (sin el modelo ni sus pesos)",
            }
        )
    else:
        out["crudos_ms"] = tiempos
    print("RESULTADO " + json.dumps(out), flush=True)


def servidor(af):
    """Cabeza de audio como proceso aparte: lee 1024 float32 por stdin y responde el logit (float32)."""
    proc = _afinidad(af)
    import torch

    torch.set_num_threads(1)
    m, _ = _modelo_torch("cabeza_audio")
    ent, sal = sys.stdin.buffer, sys.stdout.buffer
    sal.write(
        (
            json.dumps(
                {"torch_hilos": torch.get_num_threads(), "afinidad_leida": proc.cpu_affinity()}
            )
            + "\n"
        ).encode()
    )
    sal.flush()
    n = 0
    with torch.inference_mode():
        while True:
            b = ent.read(4096)
            if len(b) < 4096:
                break
            sal.write(
                struct.pack(
                    "<f", m(torch.frombuffer(bytearray(b), dtype=torch.float32).unsqueeze(0)).item()
                )
            )
            sal.flush()
            n += 1
    sal.write(
        (
            json.dumps(
                {
                    "torch_hilos": torch.get_num_threads(),
                    "hilos_so_proceso": proc.num_threads(),
                    "ventanas": n,
                    "rss_MB": proc.memory_info().rss / 1e6,
                }
            )
            + "\n"
        ).encode()
    )
    sal.flush()


# Orquestación (venv)
def tipos_de_nucleo():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    n = ctypes.c_ulong(0)
    k.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = (ctypes.c_byte * n.value)()
    k.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0)
    raw, off, filas = bytes(buf), 0, []
    while off < n.value:
        tam, _ = struct.unpack_from("<II", raw, off)
        _, _, lp, _, llc, _, eff, _ = struct.unpack_from("<IHBBBBBB", raw, off + 8)
        filas.append((lp, llc, eff))
        off += tam
    cmax = max(f[2] for f in filas)
    llc_r = {f[1] for f in filas if f[2] == cmax}
    return {
        "rendimiento": [f[0] for f in filas if f[2] == cmax],
        "eficiencia": [f[0] for f in filas if f[2] != cmax and f[1] in llc_r],
        "eficiencia_bajo_consumo": [f[0] for f in filas if f[2] != cmax and f[1] not in llc_r],
    }


def _correr(py, *args):
    r = subprocess.run(
        [str(py), __file__, *args] + (["--prueba"] if PRUEBA else []),
        capture_output=True,
        text=True,
    )
    linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
    if not linea:
        return {"error": r.stderr[-2000:], "args": list(args)}
    return json.loads(linea[0][len("RESULTADO ") :])


def main(salida):
    import numpy as np

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    grupos = tipos_de_nucleo()
    afinidades = {
        "1hilo_rendimiento": grupos["rendimiento"][:1],
        "1hilo_eficiencia": grupos["eficiencia"][:1],
        "1hilo_sin_afinidad": [],
    }
    medidas = {
        "yamnet": (PY_TF, ["--tf", "yamnet"]),
        "cabeza_audio": (PY_TORCH, ["--torch", "cabeza_audio", "0"]),
        "fisio": (PY_TORCH, ["--torch", "fisio", "0"]),
        "e2e_dos_procesos": (PY_TF, ["--tf", "e2e_dos_procesos"]),
        "e2e_un_proceso_numpy": (PY_TF, ["--tf", "e2e_un_proceso_numpy"]),
    }
    filas = []
    for rep in range(1, REPETICIONES + 1):
        for cond, af in afinidades.items():
            time.sleep(PAUSA_S)
            for nombre, (py, args) in medidas.items():
                f = _correr(py, *args, json.dumps(af))
                f.update({"repeticion": rep, "condicion": cond, "medida": nombre})
                filas.append(f)
                if "error" in f:
                    print(f"[rep {rep}] {cond} {nombre}: ERROR\n{f['error']}", flush=True)
                    continue
                print(
                    f"[rep {rep}] {cond:<20} {nombre:<22} {f['latencia']['mediana_ms']:.3f} ms (p95 {f['latencia']['p95_ms']:.3f}) "
                    f"hilos {f['hilos_leidos']}",
                    flush=True,
                )
    ram = []
    for rep in range(1, REPETICIONES + 1):
        for nombre, (py, args) in {
            "yamnet": (PY_TF, ["--tf", "ram"]),
            "cabeza_audio": (PY_TORCH, ["--torch", "cabeza_audio", "1"]),
            "fisio": (PY_TORCH, ["--torch", "fisio", "1"]),
        }.items():
            f = _correr(py, *args, "[]")
            f.update({"repeticion": rep, "medida": nombre})
            ram.append(f)
            if "error" in f:
                print(f"[rep {rep}] RAM {nombre}: ERROR\n{f['error']}", flush=True)
                continue
            print(
                f"[rep {rep}] RAM {nombre:<14} +{f['ram_MB_modelo_e_inferencia']:.1f} MB (base {f['ram_MB_linea_base']:.0f}, pico total "
                f"{f['ram_MB_proceso_total_pico']:.0f})",
                flush=True,
            )

    resumen = {}
    for cond in afinidades:
        for nombre in medidas:
            ok = [
                f
                for f in filas
                if f["condicion"] == cond and f["medida"] == nombre and "error" not in f
            ]
            if ok:
                todos = np.concatenate([f["crudos_ms"] for f in ok])
                resumen[f"{nombre}|{cond}"] = {
                    "medianas_por_repeticion_ms": [f["latencia"]["mediana_ms"] for f in ok],
                    "p95_por_repeticion_ms": [f["latencia"]["p95_ms"] for f in ok],
                    "todas_las_repeticiones": _estadisticos(todos),
                    "hilos_leidos": [f["hilos_leidos"] for f in ok],
                }
    for nombre in ("yamnet", "cabeza_audio", "fisio"):
        ok = [f for f in ram if f["medida"] == nombre and "error" not in f]
        if ok:
            resumen[f"ram|{nombre}"] = {
                k: [f[k] for f in ok]
                for k in (
                    "ram_MB_modelo_e_inferencia",
                    "ram_MB_linea_base",
                    "ram_MB_proceso_total_pico",
                )
            }
            resumen[f"ram|{nombre}"]["linea_base_incluye"] = ok[0]["linea_base_incluye"]
    sello = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_prueba" if PRUEBA else "")
    (salida / f"perfilado_audio_fisio_{sello}.json").write_text(
        json.dumps(
            {
                "fecha": datetime.now().isoformat(timespec="seconds"),
                "grupos_nucleos": grupos,
                "afinidades": afinidades,
                "protocolo": {
                    "calentamiento": CAL,
                    "medidas": MED,
                    "repeticiones": REPETICIONES,
                    "pausa_s": PAUSA_S,
                },
                "resumen": resumen,
                "latencia": filas,
                "ram": ram,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Guardado: {salida / f'perfilado_audio_fisio_{sello}.json'}", flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--prueba"]
    if a and a[0] == "--tf":
        medir_yamnet(json.loads(a[2]), a[1])
    elif a and a[0] == "--torch":
        medir_torch(a[1], json.loads(a[3]), a[2] == "1")
    elif a and a[0] == "--servidor":
        servidor(json.loads(a[1]))
    else:
        main(a[0] if a else AQUI / "salida")
