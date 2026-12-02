"""Empareja ventanas de audio/video de XD-Violence y las divide por video de origen."""

import json

import numpy as np
import pandas as pd
import soundfile as sf

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/preprocessing/xd_windows"
RAIZ = ROOT
SALIDA = AQUI / "salida"
WAV = DATA_ROOT / "audio/xd_violence" / "xdviolence_audio_16k"
SR, N_A, HOP_A, FPS, N_F = 16000, 48000, 24000, 15, 45
SPLITS = ("train", "val", "test")
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
SEMILLA, INTENTOS = 20260926, 20000


def asignar(por_grupo, objetivo, rng):
    """Reparte grupos buscando las fracciones objetivo y el equilibrio de clases."""
    total, frac_v = por_grupo.n.sum(), por_grupo.v.sum() / por_grupo.n.sum()
    grupos, n_g, v_g = por_grupo.index.to_numpy(), por_grupo.n.to_numpy(), por_grupo.v.to_numpy()
    mejor, mejor_error = None, np.inf
    for _ in range(INTENTOS):
        asign = np.empty(len(grupos), dtype=int)
        n, v = np.zeros(3), np.zeros(3)
        obj = np.array([objetivo[s] for s in SPLITS])
        for k in rng.permutation(len(grupos)):
            s = int(np.argmax((obj - n) / obj))
            asign[k] = s
            n[s] += n_g[k]
            v[s] += v_g[k]
        if n.min() == 0:
            continue
        error = np.abs(n - obj).sum() / total + np.abs(v / n - frac_v).sum()
        if error < mejor_error:
            mejor, mejor_error = asign.copy(), error
    return {g: SPLITS[s] for g, s in zip(grupos, mejor)}, float(mejor_error)


def main():
    SALIDA.mkdir(exist_ok=True)
    vids = pd.concat(
        [
            pd.read_csv(DATA_ROOT / "video/xd_violence" / "salida" / f"poses_{s}.csv")
            for s in ("test", "train")
        ],
        ignore_index=True,
    )
    vids["archivo"] = vids.rel.str.split("/").str[-1]
    vids["fuente"] = vids.archivo.str.split("__#").str[0]
    vids["label"] = (vids.codigos != "A").astype(int)
    vids["split_oficial"] = vids.split
    cod = vids.codigos.str.split("-")
    assert (cod[vids.label == 1].map(lambda c: bool({"B1", "B5"} & set(c)))).all()
    vids["muestras_audio"] = [
        sf.info(str(WAV / a.replace(".mp4", ".wav"))).frames for a in vids.archivo
    ]
    assert (vids.groupby("archivo").size() == 1).all()
    filas = []
    for v in vids.itertuples():
        k = 0
        while True:
            fa, ff = HOP_A * k, int(np.floor(22.5 * k + 0.5))
            if fa + N_A > v.muestras_audio or ff + N_F > v.frames:
                break
            filas.append((v.id, k, fa, ff))
            k += 1
    ven = pd.DataFrame(filas, columns=["id", "k", "inicio_muestra_audio", "inicio_frame15"])
    ven["inicio_s"] = ven.k * 1.5
    ven["desfase_video_audio_s"] = ven.inicio_frame15 / FPS - ven.inicio_muestra_audio / SR
    nv = ven.groupby("id").size()
    vids["ventanas"] = vids.id.map(nv).fillna(0).astype(int)
    sin = vids[vids.ventanas == 0]
    vids = vids[vids.ventanas > 0].reset_index(drop=True)
    ven = ven.merge(
        vids[["id", "rel", "archivo", "split_oficial", "fuente", "label", "codigos"]], on="id"
    )

    por_grupo = ven.groupby("fuente").agg(n=("label", "size"), v=("label", "sum"))
    objetivo = {s: int(round(FRAC[s] * len(ven))) for s in SPLITS}
    objetivo["train"] = len(ven) - objetivo["val"] - objetivo["test"]
    asign, error = asignar(por_grupo, objetivo, np.random.default_rng(SEMILLA))
    vids["split"] = vids.fuente.map(asign)
    ven["split"] = ven.fuente.map(asign)

    ver = {}
    ver["ninguna_fuente_en_dos_splits"] = bool((ven.groupby("fuente").split.nunique() == 1).all())
    ver["ningun_video_en_dos_splits"] = bool((ven.groupby("id").split.nunique() == 1).all())
    ver["ventanas_unicas"] = bool(not ven.duplicated(["id", "k"]).any())
    ver["etiqueta_constante_por_video"] = bool((ven.groupby("id").label.nunique() == 1).all())
    ver["desfase_max_s"] = float(ven.desfase_video_audio_s.abs().max())
    ver["desfase_dentro_de_1_30_s"] = ver["desfase_max_s"] <= 1 / 30 + 1e-9
    ver["ventanas_dentro_de_audio_y_video"] = bool(
        ((ven.inicio_muestra_audio + N_A) <= ven.id.map(vids.set_index("id").muestras_audio)).all()
        and ((ven.inicio_frame15 + N_F) <= ven.id.map(vids.set_index("id").frames)).all()
    )
    ver["sin_datos_recolectados"] = bool(not ven.rel.str.contains("Recolect", case=False).any())
    assert all(v for k, v in ver.items() if k != "desfase_max_s"), ver

    res = []
    for s in SPLITS:
        g, gv = ven[ven.split == s], vids[vids.split == s]
        res.append(
            dict(
                split=s,
                ventanas=len(g),
                ventanas_violencia=int(g.label.sum()),
                ventanas_normal=int((g.label == 0).sum()),
                pct_ventanas_violencia=g.label.mean(),
                videos=len(gv),
                videos_violencia=int(gv.label.sum()),
                videos_normal=int((gv.label == 0).sum()),
                fuentes=gv.fuente.nunique(),
                fuentes_youtube=int(gv[gv.fuente.str.startswith("v=")].fuente.nunique()),
                fuentes_pelicula=int(gv[~gv.fuente.str.startswith("v=")].fuente.nunique()),
                videos_de_prueba_oficial=int(gv.rel.str.startswith("test_").sum()),
                horas=len(g) * 1.5 / 3600,
            )
        )
    res = pd.DataFrame(res)
    ven.to_csv(SALIDA / "ventanas.csv", index=False)
    vids.to_csv(SALIDA / "videos.csv", index=False)
    res.to_csv(SALIDA / "resumen_por_split.csv", index=False)
    (SALIDA / "construccion.json").write_text(
        json.dumps(
            {
                "semilla": SEMILLA,
                "intentos": INTENTOS,
                "fracciones_objetivo": FRAC,
                "objetivo_ventanas": objetivo,
                "error_asignacion": error,
                "videos_con_pose": int(len(vids) + len(sin)),
                "videos_sin_ventana_completa": sin[["rel", "frames", "muestras_audio"]].to_dict(
                    "records"
                ),
                "fuentes": int(ven.fuente.nunique()),
                "verificaciones": ver,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pd.set_option("display.width", 220)
    print(res.round(3).to_string())
    print(
        json.dumps(ver, ensure_ascii=False),
        "| videos sin ventana completa:",
        len(sin),
        "| error",
        round(error, 5),
    )


if __name__ == "__main__":
    main()
