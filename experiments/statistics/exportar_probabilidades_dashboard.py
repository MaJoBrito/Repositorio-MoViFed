"""Reconstruye las probabilidades de referencia para los contrastes pareados.

Comprueba las métricas contra las tablas generadas antes de exportar por modalidad y fuente.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/statistics"
RAIZ = ROOT
SALIDA = AQUI / "salida" / "probabilidades_dashboard"
import movifed.modalities.video.esqueletos as E  # noqa: E402
import experiments.baseline.pose.paso5_evaluar as P5  # noqa: E402

MA = E.MA
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402

ALGS = ("fedavg", "fedprox", "centralizado")
AUDIO = {
    "fedavg": "audio_fedavg_sm50",
    "fedprox": "audio_fedprox_sm50",
    "centralizado": "audio_centralizado_sm20",
}
POSE = {
    "fedavg": "pose_fedavg_sm20_R300",
    "fedprox": "pose_fedprox_sm20_R300",
    "centralizado": "pose_centralizado_sm20",
}


def ref_umbral(modelo, fuente):
    return float(
        _reference_UMB()[
            (_reference_UMB().modelo == modelo)
            & (_reference_UMB().fuente == fuente)
            & (_reference_UMB().umbral != 0.5)
        ].umbral.iloc[0]
    )


def umbral_optimo_ba(p_val, y_val):
    """Selecciona el primer máximo de balanced accuracy entre los 181 umbrales candidatos."""
    from sklearn.metrics import balanced_accuracy_score

    candidatos = np.linspace(0.05, 0.95, 181)
    bas = [balanced_accuracy_score(y_val, (p_val > u).astype(int)) for u in candidatos]
    return float(candidatos[int(np.argmax(bas))])


def calibrar(L, ev, y, prefijo, ref_nombre):
    """Temperatura y umbral por fuente (val de la misma fuente); verifica contra el CSV del dashboard."""
    out = {}
    for fuente in ("previa", "recolectada"):
        v = ((ev.split == "val") & (ev.fuente == fuente)).to_numpy()
        t = ((ev.split == "test") & (ev.fuente == fuente)).to_numpy()
        T = FU.fit_temperature(L[v], y[v])
        p = FU.sigmoid(L / T)
        u = umbral_optimo_ba(p[v], y[v])
        r = metricas_extendidas(p[t] - u + 0.5, y[t], nombre="verificacion")
        ref = _reference_REF()[
            _reference_REF().nombre == f"{ref_nombre}_{fuente}_umbral_optimo"
        ].iloc[0]
        # El dashboard se calculó en GPU; en CPU los logits difieren en ~1e-6, lo que puede mover alguna
        # Ventana pegada al umbral. Se exige coincidencia a 1e-3 y se informa la diferencia máxima.
        dif = max(abs(r[k] - ref[k]) for k in ("auc", "ba", "recall_clase1", "precision_clase1"))
        assert dif < 1e-3, f"{ref_nombre} {fuente}: diferencia {dif} con el dashboard"
        assert abs(u - ref_umbral(ref_nombre, fuente)) < 1e-9, (
            f"{ref_nombre} {fuente}: umbral distinto"
        )
        out[f"{prefijo}_{fuente}_p"] = p[t]
        out[f"{prefijo}_{fuente}_umbral"] = np.array(u)
        out[f"{prefijo}_{fuente}_T"] = np.array(T)
        print(
            f"  {ref_nombre} {fuente}: AUC {r['auc']:.4f}, BA {r['ba']:.4f}, umbral {u:.3f} "
            f"(dif. máx. con el dashboard {dif:.1e})"
        )
    return out


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    disp = torch.device("cpu")
    fus = pd.read_csv(MA.SALIDA / "fusion_recolectada.csv")
    evento = dict(zip(fus.clip_key, fus.grupo_evento))

    # Audio oficial
    man_a = MA.cargar_manifiesto("audio")
    ev_a = man_a[man_a.split.isin(["val", "test"])].reset_index(drop=True)
    y_a = ev_a.etiqueta.to_numpy().astype(int)
    grupo_a = np.where(ev_a.fuente == "recolectada", ev_a.clave.map(evento), ev_a.unidad).astype(
        str
    )
    out = {}
    print("Audio oficial:")
    for alg, stem in AUDIO.items():
        L = P5.logits_red("audio", MA.SALIDA / "modelos" / f"{stem}.pt", ev_a, disp)
        out.update(calibrar(L, ev_a, y_a, alg, f"audio_oficial_{alg}"))
    for fuente in ("previa", "recolectada"):
        t = ((ev_a.split == "test") & (ev_a.fuente == fuente)).to_numpy()
        out[f"y_{fuente}"], out[f"grupo_{fuente}"] = y_a[t], grupo_a[t]
        out[f"clave_{fuente}"] = ev_a.clave.to_numpy()[t].astype(str)
    np.savez(SALIDA / "audio_oficiales.npz", **out)

    # Fusión (entradas de audio y fisio)
    yv = fus.etiqueta.to_numpy().astype(int)
    val, test = (fus.split == "val").to_numpy(), (fus.split == "test").to_numpy()
    fisio = np.load(RAIZ / "experiments/multimodal/previous" / "logits" / "fedavg_a1.npz")["fisio"][
        fus.fila_fisio.to_numpy()
    ]
    Tf = FU.fit_temperature(fisio[val], yv[val])
    fz = {
        "y": yv,
        "val": val,
        "test": test,
        "grupo": fus.grupo_evento.to_numpy().astype(str),
        "clave": fus.clip_key.to_numpy().astype(str),
        "fisio": FU.sigmoid(fisio / Tf),
    }
    ev_ar = man_a[(man_a.fuente == "recolectada") & man_a.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    va = (ev_ar.split == "val").to_numpy()
    for alg, stem in AUDIO.items():
        La = P5.logits_red("audio", MA.SALIDA / "modelos" / f"{stem}.pt", ev_ar, disp)
        Ta = FU.fit_temperature(La[va], ev_ar.etiqueta.to_numpy()[va])
        mapa = dict(zip(ev_ar.clave, FU.sigmoid(La / Ta)))
        fz[f"audio_{alg}"] = fus.clip_key.map(mapa).to_numpy().astype(float)
        ref = _reference_FUS_REF()[
            _reference_FUS_REF().modelo == f"audio {stem} (referencia)"
        ].auc.iloc[0]
        a = FU.metricas(fz[f"audio_{alg}"][test], yv[test])["auc"]
        assert abs(a - ref) < 1e-3, (alg, a, ref)
        print(f"  fusión, audio {alg}: AUC {a:.4f} (dashboard {ref:.4f})")

    # Video oficial (si hay caché)
    cache = E.LOCAL / "caracteristicas.npy"
    if not cache.exists():
        print(
            f"\nAVISO: falta {cache}.\n  Sin la caché de poses no se pueden reconstruir las probabilidades de video. "
            "Corre este script en la computadora donde se entrenó PoseTCN (11.) para completar video_oficiales.npz "
            "y la fusión."
        )
    else:
        X = torch.as_tensor(np.load(cache).astype(np.float32))
        idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
        fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
        man_v = MA.cargar_manifiesto("video")
        ev_v = man_v[man_v.split.isin(["val", "test"])].reset_index(drop=True)
        ev_v["fila"] = [fila[(f, c)] for f, c in zip(ev_v.fuente, ev_v.clave)]
        y_v = ev_v.etiqueta.to_numpy().astype(int)
        grupo_v = np.where(
            ev_v.fuente == "recolectada", ev_v.clave.map(evento), ev_v.unidad
        ).astype(str)
        outv = {}
        print("Video oficial:")
        for alg, stem in POSE.items():
            L = P5.logits_pose(stem, X, disp)[ev_v.fila.to_numpy()]
            outv.update(calibrar(L, ev_v, y_v, alg, f"pose_oficial_{alg}"))
            rec = (ev_v.fuente == "recolectada").to_numpy()
            T = float(outv[f"{alg}_recolectada_T"])
            mapa = dict(zip(ev_v.clave[rec], FU.sigmoid(L[rec] / T)))
            fz[f"video_{alg}"] = fus.clip_key.map(mapa).to_numpy().astype(float)
        for fuente in ("previa", "recolectada"):
            t = ((ev_v.split == "test") & (ev_v.fuente == fuente)).to_numpy()
            outv[f"y_{fuente}"], outv[f"grupo_{fuente}"] = y_v[t], grupo_v[t]
        np.savez(SALIDA / "video_oficiales.npz", **outv)
    np.savez(SALIDA / "fusion_recolectada.npz", **fz)
    print(f"\nGuardado en {SALIDA}")


@lru_cache(maxsize=1)
def _reference_REF():
    return pd.read_csv(
        RAIZ
        / "experiments/evaluation/metrics"
        / "salida"
        / "10_umbral_optimo_oficiales_por_clase.csv"
    )


@lru_cache(maxsize=1)
def _reference_FUS_REF():
    return pd.read_csv(
        RAIZ / "experiments/baseline/pose" / "salida" / "resultados_fedprox" / "metricas_test.csv"
    )


@lru_cache(maxsize=1)
def _reference_UMB():
    return pd.read_csv(
        RAIZ / "experiments/evaluation/metrics" / "salida" / "10_umbral_optimo_oficiales.csv"
    )


if __name__ == "__main__":
    main()
