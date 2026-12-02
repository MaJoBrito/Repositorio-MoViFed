"""Funciones compartidas de inferencia fisiológica, fusión y agrupación por episodio del protocolo
final.
"""

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/final/normalization"
D62 = AQUI.parent
RAIZ = ROOT
SALIDA = AQUI / "salida"
from movifed.evaluation.statistics import (
    ALGS,
    NOMBRE_ALG,
    auc,
    cargar,
    con_ic,
    funciones_metricas,
    holm,
    prueba_pareada,
    valores,
)

__all__ = [
    "ALGS",
    "NOMBRE_ALG",
    "auc",
    "cargar",
    "con_ic",
    "funciones_metricas",
    "holm",
    "prueba_pareada",
    "valores",
    "D62",
    "S29",
    "SALIDA",
    "OF6",
    "FU",
    "logits_fisio",
    "prob_fisio",
    "episodios",
    "fusionar",
    "umbral_optimo_ba",
    "ventanas_recolectada",
]

F02 = cargar("f02", D62 / "02_fusion.py")
E, P5, FU, MA, FED, S29 = F02.E, F02.P5, F02.FU, F02.MA, F02.FED, F02.S29
umbral_optimo_ba = F02.umbral_optimo_ba
VIDEO_OF, OF6 = F02.VIDEO_OF, F02.OF6


def ventanas_recolectada():
    disp = torch.device("cpu")
    fus0 = pd.read_csv(MA.SALIDA / "fusion_recolectada.csv")
    asig = pd.read_csv(
        RAIZ / "experiments/preprocessing/collected" / "salida" / "fisio_asignacion.csv"
    )
    tabla, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    yA = tabla[etq].to_numpy().astype(int)
    fn = F02.emparejar(fus0.drop(columns="fila_fisio"), asig, yA).fila_fisio.to_numpy()
    em = pd.read_csv(D62 / "salida" / "emparejamiento.csv")
    assert (em.fila_fisio_3A.to_numpy() == fn).all(), (
        "el emparejamiento no reproduce experiments/final/salida/emparejamiento.csv"
    )
    val, test = (fus0.split == "val").to_numpy(), (fus0.split == "test").to_numpy()
    y = fus0.etiqueta.to_numpy().astype(int)
    g = fus0.grupo_evento.to_numpy().astype(str)
    w = pd.read_csv(RAIZ / "experiments/preprocessing/collected" / "salida" / "ventanas_fusion.csv")
    assert (w.groupby("clip_key").md5.nunique() == 1).all()
    video_origen = fus0.clip_key.map(
        w.drop_duplicates("clip_key").set_index("clip_key").md5
    ).to_numpy()
    assert not pd.isna(video_origen).any()
    # Inferencia audiovisual de experiments/final/02_fusion.py para las configuraciones seleccionadas.
    man_a = MA.cargar_manifiesto("audio")
    ev_a = man_a[(man_a.fuente == "recolectada") & man_a.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    va = (ev_a.split == "val").to_numpy()
    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man_v = MA.cargar_manifiesto("video")
    ev_v = man_v[(man_v.fuente == "recolectada") & man_v.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    vv = (ev_v.split == "val").to_numpy()
    filas_v = np.array([fila[("recolectada", c)] for c in ev_v.clave])
    audio, video = {}, {}
    for alg in ALGS:
        La = P5.logits_red("audio", P5.MOD_MAESTRO / f"{P5.elegir_audio(alg)}.pt", ev_a, disp)
        Ta = FU.fit_temperature(La[va], ev_a.etiqueta.to_numpy()[va])
        audio[alg] = (
            fus0.clip_key.map(dict(zip(ev_a.clave, FU.sigmoid(La / Ta)))).to_numpy().astype(float)
        )
        stem = VIDEO_OF[alg]
        Lv = P5.logits_pose(f"pose_{stem}", X, disp)[filas_v]
        Tv = FU.fit_temperature(Lv[vv], ev_v.etiqueta.to_numpy()[vv])
        video[alg] = (
            fus0.clip_key.map(dict(zip(ev_v.clave, FU.sigmoid(Lv / Tv)))).to_numpy().astype(float)
        )
    return dict(
        fus0=fus0,
        val=val,
        test=test,
        y=y,
        g=g,
        video_origen=video_origen,
        fn=fn,
        audio=audio,
        video=video,
        tabla=tabla,
        cols=cols,
        etq=etq,
    )


def logits_fisio(ruta_pt, Xf):
    m = FED.crear_modelo("fisio", np.zeros(Xf.shape[1]), np.ones(Xf.shape[1]))
    m.load_state_dict(torch.load(ruta_pt, map_location="cpu"))
    m.eval()
    with torch.no_grad():
        return m(torch.as_tensor(Xf, dtype=torch.float32)).squeeze(1).numpy().astype(float)


def prob_fisio(logits, fn, val, y):
    """Calibra los logits fisiológicos con la temperatura de validación recolectada."""
    L = logits[fn]
    T = FU.fit_temperature(L[val], y[val])
    return FU.sigmoid(L / T)


def fusionar(P, combo, val, y):
    return F02.fusion(P, combo, val, y)[0]


def episodios(p, y, vid, g, mascara):
    """Media de las probabilidades de las ventanas de cada video (solo las ventanas de la máscara)."""
    d = pd.DataFrame({"p": p[mascara], "y": y[mascara], "v": vid[mascara], "g": g[mascara]})
    a = d.groupby("v", sort=True).agg(
        p=("p", "mean"),
        y=("y", "first"),
        y_n=("y", "nunique"),
        g=("g", "first"),
        g_n=("g", "nunique"),
        n=("p", "size"),
    )
    assert (a.y_n == 1).all(), "hay videos con ventanas de las dos clases"
    assert (a.g_n == 1).all(), "hay videos en más de un grupo de evento"
    return a.p.to_numpy(), a.y.to_numpy().astype(int), a.g.to_numpy().astype(str), a.n.to_numpy()
