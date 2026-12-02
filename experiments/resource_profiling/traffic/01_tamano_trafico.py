"""Calcula tamaño de los modelos y tráfico teórico por ronda a partir de mensajes serializados."""

import json

import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/resource_profiling/traffic"
RAIZ = ROOT
M29 = RAIZ / "experiments/federated/physiological" / "salida" / "modelos"
D33 = RAIZ / "experiments/baseline/reference" / "salida"


def kb(b):
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else (f"{b / 1e3:.1f} kB" if b >= 1e3 else f"{b} B")


def main():
    tam = []
    for nombre, f in [
        (
            "fisiológico 3A FedAvg K10 (29.)",
            M29 / "3A_sin_4_de_la_etiqueta__fisio_K10_a1_t0_r0_fedavg_R50.pt",
        ),
        (
            "fisiológico 3A sin federar (29.)",
            M29 / "3A_sin_4_de_la_etiqueta__fisio_K10_a100_t0_r0_centralizado_R50.pt",
        ),
        (
            "fisiológico oficial 11 entradas FedAvg K10 (29., referencia)",
            M29 / "1_original_referencia__fisio_K10_a1_t0_r0_fedavg_R50.pt",
        ),
        ("audio FedAvg (33.)", D33 / "audio" / "audio_fedavg.pt"),
        ("PoseTCN FedAvg (33.)", D33 / "pose" / "pose_fedavg.pt"),
    ]:
        sd = torch.load(f, map_location="cpu", weights_only=True)
        tam.append(
            {
                "modelo": nombre,
                "archivo": str(f.relative_to(RAIZ)),
                "bytes_disco": f.stat().st_size,
                "tensores": len(sd),
                "valores": int(sum(v.numel() for v in sd.values())),
                "bytes_valores_float32": int(
                    sum(v.numel() * v.element_size() for v in sd.values())
                ),
                "claves": ", ".join(f"{k}{tuple(v.shape)}" for k, v in sd.items())
                if "fisio" in nombre
                else "",
            }
        )
    tam = pd.DataFrame(tam)
    tam.to_csv(AQUI / "tamano_modelos.csv", index=False)
    reg = {
        r["modalidad"]: r
        for r in json.loads(
            (
                RAIZ
                / "experiments/resource_profiling/device"
                / "resultados"
                / "registro_mensajes.json"
            ).read_text(encoding="utf-8")
        )
    }
    pose = json.loads(
        (
            RAIZ
            / "experiments/resource_profiling/emd_fitres"
            / "salida"
            / "registro_mensaje_pose.json"
        ).read_text(encoding="utf-8")
    )
    pose = pose[0] if isinstance(pose, list) else pose
    c29 = pd.read_csv(
        RAIZ / "experiments/federated/physiological" / "salida" / "comunicacion.csv"
    ).set_index("variante")
    fitres = {
        "Audio (YAMNet + cabeza)": reg["audio_xdv"]["bytes_mensaje_FitRes_protobuf"],
        "Video (PoseTCN)": pose["bytes_mensaje_FitRes_protobuf"],
        "Fisiológico 3A (7 entradas)": int(
            c29.loc["3A_sin_4_de_la_etiqueta", "bytes_mensaje_FitRes_protobuf"]
        ),
    }
    tr = pd.DataFrame(
        [
            {"modalidad": m, "bytes_fitres": b, "K": K, "bytes_por_ronda": 2 * K * b}
            for m, b in fitres.items()
            for K in (3, 10, 50)
        ]
    )
    tr.to_csv(AQUI / "trafico_por_ronda.csv", index=False)
    md = ["| Modalidad | FitRes | K = 3 | K = 10 | K = 50 |", "|---|---|---|---|---|"]
    for m, b in fitres.items():
        md.append(f"| {m} | {kb(b)} | " + " | ".join(kb(2 * K * b) for K in (3, 10, 50)) + " |")
    md += ["", "| Modelo | Disco | Valores | Bytes de los valores (float32) |", "|---|---|---|---|"]
    md += [
        f"| {r.modelo} | {kb(r.bytes_disco)} ({r.bytes_disco} B) | {r.valores} | {r.bytes_valores_float32} B |"
        for r in tam.itertuples()
    ]
    (AQUI / "tamano_y_trafico.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(tam.claves.iloc[0])


if __name__ == "__main__":
    main()
