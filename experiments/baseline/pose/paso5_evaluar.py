"""Evalúa PoseTCN y su fusión con audio y fisiología sobre los splits del maestro.

Temperaturas y pesos se ajustan en validación. El emparejamiento fisiológico es por clase.
"""

import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import movifed.modalities.video.esqueletos as E
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.federated.modelos import crear_modelo  # noqa: E402

MOD_MAESTRO = E.MA.SALIDA / "modelos"


def elegir_audio(alg):
    """Selecciona el audio por validación entre los niveles de sobremuestreo.

    En empate a tres decimales conserva el nivel menor.
    """
    cands = []
    for pct, suf in ((0, ""), (20, "_sm20"), (50, "_sm50")):
        j = MOD_MAESTRO / f"audio_{alg}{suf}.json"
        if j.exists():
            cands.append(
                (
                    round(json.loads(j.read_text(encoding="utf-8"))["criterio_elegido"], 3),
                    -pct,
                    f"audio_{alg}{suf}",
                )
            )
    return max(cands)[2]


def algoritmo_de(nombre):
    return (
        "fedprox"
        if "fedprox" in nombre
        else "centralizado"
        if "centralizado" in nombre
        else "fedavg"
    )


@torch.no_grad()
def logits_pose(nombre, X, disp):
    m = E.PoseTCN()
    m.load_state_dict(
        torch.load(E.SALIDA / "modelos" / f"{nombre}.pt", map_location="cpu", weights_only=True)
    )
    m.to(disp).eval()
    return np.concatenate(
        [
            m(x.to(disp)).squeeze(1).cpu().numpy()
            for (x,) in DataLoader(TensorDataset(X), batch_size=2048)
        ]
    )


@torch.no_grad()
def logits_red(modalidad, ruta, filas, disp):
    m = crear_modelo("audio_xdv" if modalidad == "audio" else "video")
    m.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    m.to(disp).eval()
    ds = (
        E.MA.ClipsMaestro(filas)
        if modalidad == "video"
        else TensorDataset(*E.MA.tensores_audio(filas))
    )
    return np.concatenate(
        [
            m(x.to(disp)).squeeze(1).cpu().numpy()
            for x, _ in DataLoader(ds, batch_size=32 if modalidad == "video" else 2048)
        ]
    )


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--salida",
        default="resultados",
        help="subcarpeta de salida/ (para no pisar evaluaciones anteriores)",
    )
    RES = E.SALIDA / ap.parse_args().salida
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(E.SEMILLA)
    RES.mkdir(parents=True, exist_ok=True)
    X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man = E.MA.cargar_manifiesto("video")
    ev = man[man.split.isin(["val", "test"])].reset_index(drop=True)
    ev["fila"] = [fila[(f, c)] for f, c in zip(ev.fuente, ev.clave)]
    fus = pd.read_csv(E.MA.SALIDA / "fusion_recolectada.csv")
    evento = dict(zip(fus.clip_key, fus.grupo_evento))
    ev["unidad_ic"] = np.where(ev.fuente == "recolectada", ev.clave.map(evento), ev.unidad)
    y = ev.etiqueta.to_numpy()

    # Logits de video: esqueletos (todas las corridas disponibles)
    videos = {}
    for f in sorted((E.SALIDA / "modelos").glob("pose_*.pt")):
        videos[f"Esqueletos {f.stem.replace('pose_', '')}"] = logits_pose(f.stem, X, disp)[
            ev.fila.to_numpy()
        ]

    filas, prob_rec = [], {}
    for nombre, L in videos.items():
        for fuente in ("previa", "recolectada"):
            v = ((ev.split == "val") & (ev.fuente == fuente)).to_numpy()
            t = ((ev.split == "test") & (ev.fuente == fuente)).to_numpy()
            T = FU.fit_temperature(L[v], y[v])
            p = FU.sigmoid(L / T)
            ic = FU.bootstrap_ic(p[t], y[t], ev.unidad_ic.to_numpy()[t], rng)
            filas.append(
                {
                    "modelo": nombre,
                    "entrada": "video",
                    "test": fuente,
                    "T": round(T, 3),
                    **FU.metricas(p[t], y[t]),
                    "auc_ic95": ic["auc_ic95"],
                    "ba_ic95": ic["ba_ic95"],
                }
            )
            if fuente == "recolectada":
                rec = (ev.fuente == "recolectada").to_numpy()
                prob_rec[nombre] = dict(zip(ev.clave[rec], p[rec]))

    # Audio seleccionado en validación y fisiología para fusionar las ventanas recolectadas.
    man_a = E.MA.cargar_manifiesto("audio")
    ev_a = man_a[(man_a.fuente == "recolectada") & man_a.split.isin(["val", "test"])].reset_index(
        drop=True
    )
    yv = fus.etiqueta.to_numpy()
    val, test = (fus.split == "val").to_numpy(), (fus.split == "test").to_numpy()
    fisio = np.load(E.RAIZ / "experiments/multimodal/previous" / "logits" / "fedavg_a1.npz")[
        "fisio"
    ][fus.fila_fisio.to_numpy()]
    Tf = FU.fit_temperature(fisio[val], yv[val])
    pf = FU.sigmoid(fisio / Tf)
    audio, audio_nombre = {}, {}
    for alg in sorted({algoritmo_de(n) for n in videos}):
        audio_nombre[alg] = nom = elegir_audio(alg)
        La = logits_red("audio", MOD_MAESTRO / f"{nom}.pt", ev_a, disp)
        va = (ev_a.split == "val").to_numpy()
        Ta = FU.fit_temperature(La[va], ev_a.etiqueta.to_numpy()[va])
        audio[alg] = dict(zip(ev_a.clave, FU.sigmoid(La / Ta)))
        pa = np.array([audio[alg][c] for c in fus.clip_key[test]])  # Referencia: el audio solo
        filas.append(
            {
                "modelo": f"audio {nom} (referencia)",
                "entrada": "audio",
                "test": "recolectada",
                **FU.metricas(pa, yv[test]),
            }
        )
    print("Audio para la fusión (elegido por val):", audio_nombre)
    grupos_t = fus.grupo_evento.to_numpy()[test]
    for nombre in videos:
        alg = algoritmo_de(nombre)
        P = np.column_stack([fus.clip_key.map(prob_rec[nombre]), fus.clip_key.map(audio[alg]), pf])
        assert not np.isnan(P).any()
        for entrada, combo in (("video+audio", (1, 1, 0)), ("video+audio+fisio", (1, 1, 1))):
            k = [i for i, c in enumerate(combo) if c]
            w = np.zeros(3)
            w[k] = FU.ajustar_pesos(P[val][:, k], yv[val])
            p = FU.fusionar(P[test], np.tile(combo, (test.sum(), 1)), "pesos", w)
            ic = FU.bootstrap_ic(p, yv[test], grupos_t, rng)
            filas.append(
                {
                    "modelo": nombre,
                    "entrada": entrada,
                    "test": "recolectada",
                    **FU.metricas(p, yv[test]),
                    "auc_ic95": ic["auc_ic95"],
                    "ba_ic95": ic["ba_ic95"],
                    "pesos": [round(float(x), 3) for x in w],
                }
            )

    tabla = pd.DataFrame(filas)
    tabla.to_csv(RES / "metricas_test.csv", index=False)
    (RES / "resumen.json").write_text(
        tabla.round(4).to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8"
    )
    pd.set_option("display.width", 250)
    cols = ["modelo", "entrada", "test", "n", "auc", "auc_ic95", "ba", "ba_ic95", "ece", "pesos"]
    print(tabla[[c for c in cols if c in tabla]].round(3).to_string(index=False))
    print(f"\nGuardado en {RES}")


if __name__ == "__main__":
    main()
