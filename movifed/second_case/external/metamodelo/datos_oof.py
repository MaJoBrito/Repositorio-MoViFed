"""Carga predicciones fuera de pliegue y agrupa las modalidades por participante, emoción y bloque
temporal.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import movifed.second_case.external.config as C

PAT_AUDIO = re.compile(r"^(\d{2})_(\d{2})_\d{2}_\d_(\d{3})_\d{2}$")


def columnas(mod):
    return [f"{mod}__{c}" for c in C.CLASES[mod]]


def _leer(clave):
    ruta = Path(C.OOF[clave])
    return (
        pd.read_csv(ruta, dtype={"participante": str, "part_str": str}) if ruta.exists() else None
    )


def audio_ventanas(clave="audio_victima_60s"):
    v = _leer(clave)
    if v is None:
        return None
    disp = v.audio_disponible.astype(int).values == 1
    out = pd.DataFrame(
        {
            "participante": v.participante.str.zfill(2),
            "emocion": v.emocion.astype(int),
            "bloque": v.bloque_60s.astype(int),
            "split": np.where(
                v.split.str.startswith("oof_loso") & (v.split != "oof_loso_hombres"),
                "loso",
                np.where(v.split == "oof_loso_hombres", "hombres", "test"),
            ),
        }
    )
    for c in C.CLASES["audio"]:
        out[f"audio__{c}"] = np.where(disp, v[f"audio_p_{c}"], np.nan)
    return out


def audio_clips(clave="audio_victima_clips"):
    c = _leer(clave)
    if c is not None:
        c["participante"] = c.participante.str.zfill(2)
    return c


def fisio_bloques():
    """bloques_loso_3C.csv / bloques_test_3C.csv del modelo fisiológico (v6 o v7.1: se renombran las clases)."""
    partes = []
    for clave, split in (("fisiologico_loso", "loso"), ("fisiologico_test", "test")):
        b = _leer(clave)
        if b is None:
            continue
        cols = [c for c in b.columns if c.startswith("prob_")]
        nombres = [C.RENOMBRE_FISIO[c[5:]] for c in cols]
        P = b[cols].to_numpy(float)
        P = P / P.sum(1, keepdims=True)
        d = pd.DataFrame(
            {
                "participante": b.part_str.str.zfill(2),
                "emocion": b.emo_cod.astype(int),
                "bloque": b.bloque.astype(int),
                "split": split,
            }
        )
        for i, n in enumerate(nombres):
            d[f"fisiologico__{n}"] = P[:, i]
        partes.append(d)
    return pd.concat(partes, ignore_index=True) if partes else None


def texto_clips():
    """texto_oof_clips.csv = salida de rama_texto.procesar_carpeta (una fila por clip)."""
    t = _leer("texto_clips")
    if t is None:
        return None
    m = t["archivo"].astype(str).map(PAT_AUDIO.match)
    t = t[m.notna()].copy()
    m = m[m.notna()]
    t["participante"] = [x[1] for x in m]
    t["emocion"] = [int(x[2]) for x in m]
    t["clip"] = [int(x[3]) for x in m]
    t["bloque"] = (t["clip"] - 1) // C.CLIPS_BLOQUE
    t["disponible"] = pd.to_numeric(t.txt_disponible, errors="coerce").fillna(0).astype(int)
    for c in C.CLASES["texto"]:
        t[f"texto__{c}"] = pd.to_numeric(t[f"txt_emo_{c}"], errors="coerce")
    return t


def texto_bloques():
    t = texto_clips()
    if t is None:
        return None
    cols = columnas("texto")
    g = (
        t[t.disponible == 1]
        .groupby(["participante", "emocion", "bloque"])[cols]
        .mean()
        .reset_index()
    )
    g[cols] = g[cols].div(g[cols].sum(1), axis=0)
    return g


def video_clips():
    """video_oof_clips.csv = oof_video_final.csv (clip, part, emo, cam, frase, p_<clase>)."""
    v = _leer("video_clips")
    if v is None:
        return None
    v = pd.read_csv(C.OOF["video_clips"], dtype={"part": str, "cam": str, "frase": str})
    v["participante"] = v.part.str.zfill(2)
    v["emocion"] = v.emo.astype(int)
    v["clip"] = pd.to_numeric(v.frase, errors="coerce")
    v = v.dropna(subset=["clip"])
    v["clip"] = v["clip"].astype(int)
    v["bloque"] = (v["clip"] - 1) // C.CLIPS_BLOQUE
    for c in C.CLASES["video"]:
        v[f"video__{c}"] = v[f"p_{c}"].astype(float)
    return v


def video_bloques():
    v = video_clips()
    if v is None:
        return None
    return v.groupby(["participante", "emocion", "bloque"])[columnas("video")].mean().reset_index()


def dataset_victima():
    """Una fila por (participante, emoción, bloque de 60 s) con las probabilidades de cada modalidad."""
    if C.PARTICIPANTES_HOMBRES is None:
        raise FileNotFoundError(
            "Falta cohort.toml externo: participant_groups.excluded_from_victim"
        )
    llave = ["participante", "emocion", "bloque"]
    fuentes = {
        "audio": audio_ventanas(),
        "fisiologico": fisio_bloques(),
        "video": video_bloques(),
        "texto": texto_bloques() if C.TEXTO_APRENDER_CON_ACTORES else None,
    }
    presentes = [k for k in C.MODALIDADES_VICTIMA if fuentes.get(k) is not None and len(fuentes[k])]
    df = None
    for k in presentes:
        d = fuentes[k].rename(columns={"split": f"split_{k}"})
        df = d if df is None else df.merge(d, on=llave, how="outer")
    sp = [c for c in df.columns if c.startswith("split_")]
    df["split"] = df[sp].bfill(axis=1).iloc[:, 0]
    conocido = df.dropna(subset=["split"]).groupby("participante").split.first()
    df["split"] = df.split.fillna(df.participante.map(conocido)).fillna("loso")
    df = df.drop(columns=sp)
    df = df[
        df.emocion.isin([c for cs in C.GRUPOS.values() for c in cs])
    ]  # Sorprendido: ninguna rama lo modela
    df = df[
        ~df.participante.isin(C.PARTICIPANTES_HOMBRES)
    ]  # metamodelo de la víctima: solo mujeres
    df["split"] = "loso"
    for k in presentes:
        df[f"{k}__disponible"] = df[columnas(k)].notna().all(1).astype(int)
    df["riesgo"] = df.emocion.map(C.RIESGO_POR_EMOCION)
    return df.sort_values(llave).reset_index(drop=True), presentes


def dataset_agresor():
    """Audio (y texto si existe) de los hombres, OOF LOSO del modelo de agresor."""
    a = audio_ventanas("audio_agresor_60s")
    if a is None:
        return None, []
    a = a[a.emocion.isin([c for cs in C.GRUPOS.values() for c in cs])]
    mods = ["audio"]
    t = texto_bloques() if C.TEXTO_APRENDER_CON_ACTORES else None
    if t is not None:
        a = a.merge(t, on=["participante", "emocion", "bloque"], how="left")
        mods.append("texto")
    return a.reset_index(drop=True), mods


def matrices(df, modalidades):
    return {
        m: df[columnas(m)].to_numpy(float) for m in modalidades if all(c in df for c in columnas(m))
    }
