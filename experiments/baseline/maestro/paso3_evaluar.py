"""Evalúa los clasificadores del maestro y su fusión con calibración por fuente."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import movifed.simulation.maestro as M
import movifed.fusion.fusion as FU  # noqa: E402
from movifed.federated.modelos import crear_modelo  # noqa: E402

RES = M.FEDERADO / "resultados"
VID = M.SALIDA / "modelos" / "descontinuado"  # Video del maestro (descontinuado)
MODELOS = {
    "original (6., FedAvg α=1)": {
        "video": RES / "descontinuado" / "video_K10_a1_t0_r0_fedavg_R50_modelo_global.pt",
        "audio": RES / "audio_xdv_K10_a1_t0_r0_fedavg_R50_modelo_global.pt",
    },
    "maestro FedAvg": {
        "video": VID / "video_fedavg.pt",
        "audio": M.SALIDA / "modelos" / "audio_fedavg.pt",
    },
    "maestro centralizado": {
        "video": VID / "video_centralizado.pt",
        "audio": M.SALIDA / "modelos" / "audio_centralizado.pt",
    },
}
# Audio con los recolectados sobremuestreados (_smPP); el video es el del maestro del mismo algoritmo.
# Nivel elegido por val (empates a 3 decimales -> el nivel más bajo): FedAvg sm50, centralizado sm20.
for _pct in (20, 50):
    for _alg, _nom in (("fedavg", "FedAvg"), ("centralizado", "centralizado")):
        MODELOS[f"maestro {_nom} + audio sobremuestreado {_pct} %"] = {
            "video": VID / f"video_{_alg}.pt",
            "audio": M.SALIDA / "modelos" / f"audio_{_alg}_sm{_pct}.pt",
        }
# El audio FedProx se fusiona con VideoDSCNN FedAvg; no hay referencia VideoDSCNN FedProx.
for _suf, _txt in (
    ("", "sin sobremuestreo"),
    ("_sm20", "sobremuestreado 20 %"),
    ("_sm50", "sobremuestreado 50 %"),
):
    MODELOS[f"audio FedProx {_txt} (video FedAvg)"] = {
        "video": VID / "video_fedavg.pt",
        "audio": M.SALIDA / "modelos" / f"audio_fedprox{_suf}.pt",
    }


@torch.no_grad()
def logits(modalidad, ruta, filas, disp):
    modelo = crear_modelo("audio_xdv" if modalidad == "audio" else "video")
    modelo.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    modelo.to(disp).eval()
    ds = M.ClipsMaestro(filas) if modalidad == "video" else TensorDataset(*M.tensores_audio(filas))
    lote = 32 if modalidad == "video" else 2048
    return np.concatenate(
        [modelo(x.to(disp)).squeeze(1).cpu().numpy() for x, _ in DataLoader(ds, batch_size=lote)]
    )


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--salida",
        default="resultados",
        help="subcarpeta de salida/ (para no pisar evaluaciones anteriores)",
    )
    SAL = M.SALIDA / ap.parse_args().salida
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(M.SEMILLA)
    SAL.mkdir(exist_ok=True)
    man = {m: M.cargar_manifiesto(m) for m in ("video", "audio")}
    evalset = {m: man[m][man[m].split.isin(["val", "test"])].reset_index(drop=True) for m in man}
    fus = pd.read_csv(M.SALIDA / "fusion_recolectada.csv")
    fisio_logit = np.load(M.RAIZ / "experiments/multimodal/previous" / "logits" / "fedavg_a1.npz")[
        "fisio"
    ][fus.fila_fisio.to_numpy()]
    # Unidad de remuestreo del bootstrap: archivo (previa) o grupo de evento (recolectada)
    evento = dict(zip(fus.clip_key, fus.grupo_evento))
    for e in evalset.values():
        e["unidad_ic"] = np.where(e.fuente == "recolectada", e.clave.map(evento), e.unidad)

    filas, temps = [], []
    for nombre, rutas in MODELOS.items():
        if not all(r.exists() for r in rutas.values()):
            print(f"{nombre}: faltan modelos, se omite")
            continue
        L = {m: logits(m, rutas[m], evalset[m], disp) for m in ("video", "audio")}
        prob_rec = {}
        for m in ("video", "audio"):
            e = evalset[m]
            for fuente in ("previa", "recolectada"):
                v = ((e.split == "val") & (e.fuente == fuente)).to_numpy()
                t = ((e.split == "test") & (e.fuente == fuente)).to_numpy()
                T = FU.fit_temperature(L[m][v], e.etiqueta.to_numpy()[v])
                p = FU.sigmoid(L[m] / T)
                y = e.etiqueta.to_numpy()
                ic = FU.bootstrap_ic(p[t], y[t], e.unidad_ic.to_numpy()[t], rng)
                filas.append(
                    {
                        "modelo": nombre,
                        "entrada": m,
                        "test": fuente,
                        **FU.metricas(p[t], y[t]),
                        "auc_ic95": ic["auc_ic95"],
                        "ba_ic95": ic["ba_ic95"],
                        "ece_sin_calibrar": FU.metricas(FU.sigmoid(L[m][t]), y[t])["ece"],
                    }
                )
                temps.append({"modelo": nombre, "entrada": m, "fuente": fuente, "T": round(T, 3)})
                if fuente == "recolectada":  # Probabilidades por clip, para la fusión
                    prob_rec[m] = dict(
                        zip(
                            e.clave[(e.fuente == "recolectada").to_numpy()],
                            p[(e.fuente == "recolectada").to_numpy()],
                        )
                    )
        # Fusión sobre las ventanas recolectadas (val para T de fisio y pesos; test para medir)
        y = fus.etiqueta.to_numpy()
        val, test = (fus.split == "val").to_numpy(), (fus.split == "test").to_numpy()
        Tf = FU.fit_temperature(fisio_logit[val], y[val])
        P = np.column_stack(
            [
                fus.clip_key.map(prob_rec["video"]),
                fus.clip_key.map(prob_rec["audio"]),
                FU.sigmoid(fisio_logit / Tf),
            ]
        )
        assert not np.isnan(P).any(), "faltan probabilidades de algún clip recolectado"
        pesos = FU.ajustar_pesos(P[val], y[val])
        pesos_av = FU.ajustar_pesos(P[val][:, :2], y[val])
        grupos_t = fus.grupo_evento.to_numpy()[test]
        for entrada, combo, w in (
            ("audio+video", (1, 1, 0), np.r_[pesos_av, 0.0]),
            ("audio+video+fisio", (1, 1, 1), pesos),
        ):
            p = FU.fusionar(P[test], np.tile(combo, (test.sum(), 1)), "pesos", w)
            ic = FU.bootstrap_ic(p, y[test], grupos_t, rng)
            filas.append(
                {
                    "modelo": nombre,
                    "entrada": entrada,
                    "test": "recolectada",
                    **FU.metricas(p, y[test]),
                    "auc_ic95": ic["auc_ic95"],
                    "ba_ic95": ic["ba_ic95"],
                    "pesos": [round(float(x), 3) for x in w],
                }
            )
        temps.append(
            {"modelo": nombre, "entrada": "fisio", "fuente": "recolectada", "T": round(Tf, 3)}
        )

    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / "metricas_test.csv", index=False)
    pd.DataFrame(temps).to_csv(SAL / "temperaturas.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    cols = [
        "modelo",
        "entrada",
        "test",
        "n",
        "positivos",
        "auc",
        "auc_ic95",
        "ba",
        "ba_ic95",
        "ece",
        "ece_sin_calibrar",
    ]
    print(tabla[[c for c in cols if c in tabla]].round(3).to_string(index=False))
    for _, r in tabla[tabla.pesos.notna()].iterrows() if "pesos" in tabla else []:
        print(f"  pesos de fusión ({r.modelo}, {r.entrada}): video/audio/fisio = {r.pesos}")
    (SAL / "resumen.json").write_text(
        tabla.round(4).to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\nGuardado en {SAL}")


if __name__ == "__main__":
    main()
