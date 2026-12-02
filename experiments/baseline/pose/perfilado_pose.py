"""Mide latencia de inferencia de YOLOv8n-pose y PoseTCN en CPU."""

import json
import subprocess
import sys
import time

import movifed.modalities.video.esqueletos as E


def medir(que, hilos, lado=640):
    import logging
    import numpy as np
    import torch

    torch.set_num_threads(1 if hilos == 1 else torch.get_num_threads())
    tiempos = []
    if que == "yolo":
        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        from ultralytics import YOLO

        m = YOLO(str(E.YOLO_PESOS))
        img = (np.random.default_rng(0).random((640, 360, 3)) * 255).astype(
            np.uint8
        )  # Frame vertical típico
        for i in range(110):
            t = time.perf_counter()
            m.predict(img, imgsz=lado, device="cpu", verbose=False)
            if i >= 10:
                tiempos.append((time.perf_counter() - t) * 1000)
        n_param = sum(p.numel() for p in m.model.parameters())
    else:
        m = E.PoseTCN().eval()
        x = torch.randn(1, E.FRAMES, E.num_caracteristicas())
        with torch.inference_mode():
            for i in range(110):
                t = time.perf_counter()
                m(x)
                if i >= 10:
                    tiempos.append((time.perf_counter() - t) * 1000)
        n_param = sum(p.numel() for p in m.parameters())
    tiempos.sort()
    print(
        "RESULTADO "
        + json.dumps(
            {
                "modelo": que,
                "lado": lado,
                "hilos": hilos if hilos == 1 else torch.get_num_threads(),
                "parametros": int(n_param),
                "mediana_ms": tiempos[50],
                "p95_ms": tiempos[95],
            }
        ),
        flush=True,
    )


def main():
    filas = []
    for que, lado in (("yolo", 640), ("yolo", 320), ("tcn", 0)):
        for hilos in (1, 0):
            r = subprocess.run(
                [sys.executable, __file__, "--uno", que, str(hilos), str(lado)],
                capture_output=True,
                text=True,
            )
            linea = [texto for texto in r.stdout.splitlines() if texto.startswith("RESULTADO ")]
            if not linea:
                raise SystemExit(r.stderr[-1500:])
            filas.append(json.loads(linea[0][10:]))
            f = filas[-1]
            print(
                f"{f['modelo']:<5} {f['lado'] or '':>4} px  {f['hilos']:>2} hilo(s): {f['mediana_ms']:.1f} ms (p95 {f['p95_ms']:.1f})",
                flush=True,
            )
    # Costo por ventana de 3 s (45 frames) del nodo completo, con 1 hilo
    tcn = next(f for f in filas if f["modelo"] == "tcn" and f["hilos"] == 1)["mediana_ms"]
    resumen = {}
    for lado in (640, 320):
        y = next(
            f for f in filas if f["modelo"] == "yolo" and f["lado"] == lado and f["hilos"] == 1
        )["mediana_ms"]
        resumen[f"{lado}px"] = {
            "pose_ms_por_frame": y,
            "ventana_3s_ms": 45 * y + tcn,
            "fraccion_de_tiempo_real": (45 * y + tcn) / 3000,
            "cumple_15fps_en_vivo": y < 1000 / 15,
        }
    E.SALIDA.mkdir(exist_ok=True)
    (E.SALIDA / "perfilado_pose.json").write_text(
        json.dumps(
            {"mediciones": filas, "nodo_por_ventana_1hilo": resumen}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    for k, v in resumen.items():
        print(
            f"Nodo completo a {k}, 1 hilo: {v['ventana_3s_ms']:.0f} ms por ventana de 3 s "
            f"({v['fraccion_de_tiempo_real']:.0%} del tiempo real); 15 FPS en vivo: {'sí' if v['cumple_15fps_en_vivo'] else 'no'}"
        )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--uno":
        medir(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
