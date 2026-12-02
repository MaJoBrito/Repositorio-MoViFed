"""Evalúa los modelos seleccionados en entrenamiento, validación y prueba, separados por fuente."""

import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
SALIDA = AQUI / "salida"
TOLERANCIA = 0.01

AUDIO_OFICIALES = {
    "audio_oficial_fedavg": "audio_fedavg_sm50",
    "audio_oficial_fedprox": "audio_fedprox_sm50",
    "audio_oficial_centralizado": "audio_centralizado_sm20",
}
POSE_OFICIALES = {
    "pose_oficial_fedavg": "pose_fedavg_sm20_R300",
    "pose_oficial_fedprox": "pose_fedprox_sm20_R300",
    "pose_oficial_centralizado": "pose_centralizado_sm20",
}
FISIO_OFICIALES = {  # (nombre de corrida, algoritmo, K, alfa).
    "fisio_oficial_centralizado": (
        "fisio_K10_a100_t0_r0_centralizado_R50",
        "centralizado",
        10,
        100.0,
    ),
    "fisio_oficial_fedavg": ("fisio_K10_a1_t0_r0_fedavg_R50", "fedavg", 10, 1.0),
    "fisio_oficial_fedprox": ("fisio_K10_a1_t0_r0_fedprox_mu0.01_R50", "fedprox", 10, 1.0),
}


def _verificar_entorno():
    movifed = CACHE_ROOT
    faltan = [
        p
        for p in [
            movifed / "esqueletos" / "caracteristicas.npy",
            RAIZ / "experiments/baseline/maestro" / "salida" / "modelos" / "audio_fedavg_sm50.pt",
            RAIZ / "experiments/baseline/pose" / "salida" / "modelos" / "pose_fedavg_sm20_R300.pt",
        ]
        if not p.exists()
    ]
    if faltan:
        print("Falta el entorno/caché local o algún checkpoint oficial. Falta:")
        for f in faltan:
            print(f"  - {f}")
        sys.exit(1)


def evaluar_audio_video():
    import movifed.modalities.video.esqueletos as E  # noqa: E402
    import experiments.baseline.maestro.paso3_evaluar as P3  # noqa: E402
    import experiments.baseline.pose.paso5_evaluar as P5  # noqa: E402
    import movifed.fusion.fusion as FU  # noqa: E402
    from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

    MA = E.MA
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    filas = []

    man_a = MA.cargar_manifiesto("audio")
    ev_a = man_a[man_a.split.isin(["train", "val", "test"])].reset_index(drop=True)
    for nombre, stem in AUDIO_OFICIALES.items():
        ruta = MA.SALIDA / "modelos" / f"{stem}.pt"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        L = P3.logits("audio", ruta, ev_a, disp)
        y_all = ev_a.etiqueta.to_numpy()
        for fuente in ("previa", "recolectada"):
            v = ((ev_a.split == "val") & (ev_a.fuente == fuente)).to_numpy()
            if v.sum() == 0 or len(np.unique(y_all[v])) < 2:
                continue
            T = FU.fit_temperature(L[v], y_all[v])
            p = FU.sigmoid(L / T)
            for split in ("train", "val", "test"):
                m = ((ev_a.split == split) & (ev_a.fuente == fuente)).to_numpy()
                if m.sum() == 0:
                    continue
                r = metricas_extendidas(p[m], y_all[m], nombre=f"{nombre}_{fuente}_{split}")
                r.update({"modelo": nombre, "entrada": "audio", "fuente": fuente, "split": split})
                guardar(
                    r,
                    SALIDA / "json" / "oficiales_train_val_test",
                    carpeta_png=SALIDA / "matrices_confusion",
                )
                filas.append(r)

    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man_v = MA.cargar_manifiesto("video")
    ev_v = man_v[man_v.split.isin(["train", "val", "test"])].reset_index(drop=True)
    ev_v["fila"] = [fila[(f, c)] for f, c in zip(ev_v.fuente, ev_v.clave)]
    y_all_v = ev_v.etiqueta.to_numpy()
    for nombre, stem in POSE_OFICIALES.items():
        ruta = E.SALIDA / "modelos" / f"{stem}.pt"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        L = P5.logits_pose(stem, X, disp)[ev_v.fila.to_numpy()]
        for fuente in ("previa", "recolectada"):
            v = ((ev_v.split == "val") & (ev_v.fuente == fuente)).to_numpy()
            if v.sum() == 0 or len(np.unique(y_all_v[v])) < 2:
                continue
            T = FU.fit_temperature(L[v], y_all_v[v])
            p = FU.sigmoid(L / T)
            for split in ("train", "val", "test"):
                m = ((ev_v.split == split) & (ev_v.fuente == fuente)).to_numpy()
                if m.sum() == 0:
                    continue
                r = metricas_extendidas(p[m], y_all_v[m], nombre=f"{nombre}_{fuente}_{split}")
                r.update({"modelo": nombre, "entrada": "video", "fuente": fuente, "split": split})
                guardar(
                    r,
                    SALIDA / "json" / "oficiales_train_val_test",
                    carpeta_png=SALIDA / "matrices_confusion",
                )
                filas.append(r)
    return filas


def evaluar_fisio():
    import movifed.federated.federado as F  # noqa: E402
    from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    filas = []
    for nombre, (_corrida, algoritmo, K, alfa) in FISIO_OFICIALES.items():
        ruta = (
            RAIZ
            / "experiments/federated/audio_fisio"
            / "resultados"
            / f"{_corrida}_modelo_global.pt"
        )
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        a = F.args_desde(modalidad="fisio", K=K, alfa=alfa, tasa=0.0, rep=0, algoritmo=algoritmo)
        hog, test, media, desvio = F.cargar_hogares(a)
        modelo = F.crear_modelo("fisio", media, desvio).to(disp)
        modelo.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))

        pool_train = ConcatDataset(list(hog.values()))
        for split, ds in (("train", pool_train), ("test", test)):
            _, p, y = F.evaluar(modelo, ds, disp, lote=64)
            r = metricas_extendidas(p, y, nombre=f"{nombre}_{split}")
            r.update({"modelo": nombre, "entrada": "fisio", "fuente": "N/A", "split": split})
            guardar(
                r,
                SALIDA / "json" / "oficiales_train_val_test",
                carpeta_png=SALIDA / "matrices_confusion",
            )
            filas.append(r)
        print(f"{nombre}: val no aplica (no existe ese split en el entorno federado base, 6.)")
    return filas


def _verificar_contra_publicado(tabla):
    """Muestra la tabla de test para contrastar manualmente las configuraciones por fuente."""
    print(
        "\n=== Split 'test' recalculado aquí -- comparar a mano contra las fuentes del docstring ==="
    )
    print(
        tabla[tabla.split == "test"][["nombre", "fuente", "ba", "f1", "auc", "recall_clase1"]]
        .round(3)
        .to_string(index=False)
    )
    print(
        "\nSi algún BA/F1/AUC de test no coincide (tolerancia ~0.01) con esas fuentes, NO usar los"
    )
    print("valores de train/val de esa corrida en la tesis todavía -- avisar antes de reportarlos.")


def main():
    _verificar_entorno()
    filas = evaluar_audio_video() + evaluar_fisio()
    tabla = pd.DataFrame(filas).drop(columns="matriz_confusion")
    tabla.to_csv(SALIDA / "09_train_val_test_oficiales.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== Métricas por split (todas las corridas) ===")
    print(
        tabla[
            ["nombre", "modelo", "entrada", "fuente", "split", "ba", "f1", "auc", "recall_clase1"]
        ]
        .round(3)
        .to_string(index=False)
    )
    _verificar_contra_publicado(tabla)
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
