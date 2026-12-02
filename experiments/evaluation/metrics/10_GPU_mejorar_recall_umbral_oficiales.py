"""Selecciona el umbral de los modelos unimodales en validación y evalúa sus métricas en test."""

import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
SALIDA = AQUI / "salida"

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


def _verificar_entorno():
    movifed = CACHE_ROOT
    faltan = [
        p
        for p in [
            movifed / "esqueletos" / "caracteristicas.npy",
            RAIZ / "experiments/baseline/maestro" / "salida" / "modelos" / "audio_fedavg_sm50.pt",
        ]
        if not p.exists()
    ]
    if faltan:
        print("Falta el entorno/caché local. Falta:")
        for f in faltan:
            print(f"  - {f}")
        sys.exit(1)


def umbral_optimo_ba(p_val, y_val):
    candidatos = np.linspace(0.05, 0.95, 181)
    bas = [balanced_accuracy_score(y_val, (p_val > u).astype(int)) for u in candidatos]
    return float(candidatos[int(np.argmax(bas))])


def main():
    _verificar_entorno()
    import movifed.modalities.video.esqueletos as E  # noqa: E402
    import experiments.baseline.maestro.paso3_evaluar as P3  # noqa: E402
    import experiments.baseline.pose.paso5_evaluar as P5  # noqa: E402
    import movifed.fusion.fusion as FU  # noqa: E402
    from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

    MA = E.MA
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    filas = []

    man_a = MA.cargar_manifiesto("audio")
    ev_a = man_a[man_a.split.isin(["val", "test"])].reset_index(drop=True)
    y_a = ev_a.etiqueta.to_numpy()
    for nombre, stem in AUDIO_OFICIALES.items():
        ruta = MA.SALIDA / "modelos" / f"{stem}.pt"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        L = P3.logits("audio", ruta, ev_a, disp)
        for fuente in ("previa", "recolectada"):
            v = ((ev_a.split == "val") & (ev_a.fuente == fuente)).to_numpy()
            t = ((ev_a.split == "test") & (ev_a.fuente == fuente)).to_numpy()
            if v.sum() == 0 or t.sum() == 0 or len(np.unique(y_a[v])) < 2:
                continue
            T = FU.fit_temperature(L[v], y_a[v])
            p = FU.sigmoid(L / T)
            u = umbral_optimo_ba(p[v], y_a[v])

            r05 = metricas_extendidas(p[t], y_a[t], nombre=f"{nombre}_{fuente}_umbral0.5")
            ru = metricas_extendidas(
                p[t] - u + 0.5, y_a[t], nombre=f"{nombre}_{fuente}_umbral_optimo"
            )
            guardar(
                r05, SALIDA / "json" / "umbral_oficiales", carpeta_png=SALIDA / "matrices_confusion"
            )
            guardar(
                ru, SALIDA / "json" / "umbral_oficiales", carpeta_png=SALIDA / "matrices_confusion"
            )
            for r, umbral in ((r05, 0.5), (ru, round(u, 3))):
                filas.append(
                    {
                        "modelo": nombre,
                        "entrada": "audio",
                        "fuente": fuente,
                        "umbral": umbral,
                        "ba": r["ba"],
                        "f1": r["f1"],
                        "auc": r["auc"],
                        "recall_clase1": r["recall_clase1"],
                        "precision_clase1": r["precision_clase1"],
                    }
                )

    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man_v = MA.cargar_manifiesto("video")
    ev_v = man_v[man_v.split.isin(["val", "test"])].reset_index(drop=True)
    ev_v["fila"] = [fila[(f, c)] for f, c in zip(ev_v.fuente, ev_v.clave)]
    y_v = ev_v.etiqueta.to_numpy()
    for nombre, stem in POSE_OFICIALES.items():
        ruta = E.SALIDA / "modelos" / f"{stem}.pt"
        if not ruta.exists():
            print(f"falta {ruta}, se omite")
            continue
        L = P5.logits_pose(stem, X, disp)[ev_v.fila.to_numpy()]
        for fuente in ("previa", "recolectada"):
            v = ((ev_v.split == "val") & (ev_v.fuente == fuente)).to_numpy()
            t = ((ev_v.split == "test") & (ev_v.fuente == fuente)).to_numpy()
            if v.sum() == 0 or t.sum() == 0 or len(np.unique(y_v[v])) < 2:
                continue
            T = FU.fit_temperature(L[v], y_v[v])
            p = FU.sigmoid(L / T)
            u = umbral_optimo_ba(p[v], y_v[v])

            r05 = metricas_extendidas(p[t], y_v[t], nombre=f"{nombre}_{fuente}_umbral0.5")
            ru = metricas_extendidas(
                p[t] - u + 0.5, y_v[t], nombre=f"{nombre}_{fuente}_umbral_optimo"
            )
            guardar(
                r05, SALIDA / "json" / "umbral_oficiales", carpeta_png=SALIDA / "matrices_confusion"
            )
            guardar(
                ru, SALIDA / "json" / "umbral_oficiales", carpeta_png=SALIDA / "matrices_confusion"
            )
            for r, umbral in ((r05, 0.5), (ru, round(u, 3))):
                filas.append(
                    {
                        "modelo": nombre,
                        "entrada": "video",
                        "fuente": fuente,
                        "umbral": umbral,
                        "ba": r["ba"],
                        "f1": r["f1"],
                        "auc": r["auc"],
                        "recall_clase1": r["recall_clase1"],
                        "precision_clase1": r["precision_clase1"],
                    }
                )

    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "10_umbral_optimo_oficiales.csv", index=False)
    pd.set_option("display.width", 220)
    print(tabla.round(3).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")
    print("\nEl AUC debe ser igual en ambas filas (0.5 vs umbral óptimo) de cada modelo/fuente --")
    print("si no, algo salió mal (revisar antes de usar estos números).")


if __name__ == "__main__":
    main()
