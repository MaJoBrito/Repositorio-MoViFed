"""Valida modelos y fusión con cinco pliegues agrupados por personas.

Las escenas compartidas permanecen en un mismo grupo. También se evalúan los modelos locales de
cada hogar.
"""

import argparse
import ctypes
import json
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, TensorDataset

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/people"
RAIZ = ROOT
import movifed.modalities.video.esqueletos as E  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402

MA = E.MA
import movifed.federated.federado as F  # noqa: E402
import movifed.federated.modelos as modelos  # noqa: E402

SALIDA = AQUI / "salida"
SEMILLA, N_PLIEGUES, INTENTOS = MA.SEMILLA, 5, 20000
MU = 0.01
CONFIG = {  # (modalidad, algoritmo): (sobremuestreo %, rondas)
    ("audio", "fedavg"): (50, 50),
    ("audio", "fedprox"): (50, 50),
    ("audio", "centralizado"): (20, 50),
    ("pose", "fedavg"): (20, 300),
    ("pose", "fedprox"): (20, 300),
    ("pose", "centralizado"): (20, 50),
}
NOMBRE_FED = {"audio": "audio_xdv", "pose": "pose"}

_crear_original = modelos.crear_modelo
F.crear_modelo = lambda m, *a, **k: E.PoseTCN() if m == "pose" else _crear_original(m, *a, **k)
F.LOTE["pose"], F.LR["pose"], F.WEIGHT_DECAY["pose"] = 32, 1e-3, 1e-4


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def armar_pliegues():
    """{grupo: pliegue}, equilibrando ventanas únicas y proporción de V entre los 5 pliegues."""
    man = MA.cargar_manifiesto("video")
    rec = man[man.fuente == "recolectada"].drop_duplicates("clave")
    por = rec.groupby("unidad").agg(n=("etiqueta", "size"), v=("etiqueta", "sum"))
    rng = np.random.default_rng(SEMILLA)
    total, fv = por.n.sum(), por.v.sum() / por.n.sum()
    mejor, err_min = None, np.inf
    for _ in range(INTENTOS):
        n, v, asign = np.zeros(N_PLIEGUES), np.zeros(N_PLIEGUES), {}
        for g in rng.permutation(por.index.to_numpy()):
            k = int(np.argmin(n))
            asign[g] = k
            n[k] += por.n[g]
            v[k] += por.v[g]
        if (n == 0).any():
            continue
        err = np.abs(n - total / N_PLIEGUES).sum() / total + np.abs(v / n - fv).sum()
        if err < err_min:
            mejor, err_min = asign, err
    return mejor


def particion(pliegue, asign):
    """Manifiesto de video (para pose) y de audio del pliegue: previos del maestro + recolectados."""
    test_g = {g for g, k in asign.items() if k == pliegue}
    val_g = {g for g, k in asign.items() if k == (pliegue + 1) % N_PLIEGUES}
    vf = pd.read_csv(MA.RECOLECCION / "ventanas_fusion.csv")
    grupos = pd.read_csv(MA.SALIDA / "grupos_personas.csv")
    vf["unidad"] = "G" + vf.persona.map(dict(zip(grupos.persona, grupos.grupo_personas))).astype(
        str
    )
    vf["split"] = np.where(
        vf.unidad.isin(test_g), "test", np.where(vf.unidad.isin(val_g), "val", "train")
    )
    tr = vf[vf.split == "train"].drop_duplicates(["hogar", "clip_key"])
    ot = vf[vf.split != "train"].drop_duplicates("clip_key")
    rec = pd.concat([tr.assign(hogar=tr.hogar.astype(str)), ot.assign(hogar="")])
    rec = (
        rec[["clip_key", "split", "hogar", "etiqueta", "unidad", "idx_audio", "grupo"]]
        .rename(columns={"clip_key": "clave", "grupo": "grupo_evento"})
        .assign(fuente="recolectada")
    )
    salida = {}
    for mod in ("video", "audio"):
        prev = MA.cargar_manifiesto(mod)
        prev = prev[prev.fuente == "previa"].copy()
        prev["grupo_evento"] = prev.unidad
        r = rec.copy()
        if mod == "audio":
            r["parte"], r["indice"] = "recolectada", r.idx_audio.astype(int)
        salida[mod] = pd.concat([prev, r], ignore_index=True)
    assert not (
        set(
            salida["video"].clave[
                (salida["video"].split == "test") & (salida["video"].fuente == "recolectada")
            ]
        )
        & set(
            salida["video"].clave[
                (salida["video"].split != "test") & (salida["video"].fuente == "recolectada")
            ]
        )
    ), "fuga"
    return salida


class Datos:
    def __init__(self):
        self.X = torch.as_tensor(np.load(E.LOCAL / "caracteristicas.npy").astype(np.float32))
        idx = pd.read_csv(E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
        self.fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}

    def tensores(self, mod, filas, espejo=False):
        if mod == "audio":
            x, y = MA.tensores_audio(filas.reset_index(drop=True))
        else:
            x = self.X[
                torch.as_tensor([self.fila[(f, c)] for f, c in zip(filas.fuente, filas.clave)])
            ]
            y = torch.as_tensor(filas.etiqueta.to_numpy(), dtype=torch.float32)
            if espejo:
                x, y = torch.cat([x, E.espejar(x)]), torch.cat([y, y])
        return x, y


def sobremuestrear(tr, pct):
    n_prev, n_rec = (tr.fuente == "previa").sum(), (tr.fuente == "recolectada").sum()
    r = max(1, round(pct / (100 - pct) * n_prev / n_rec)) if pct and n_rec else 1
    return pd.concat(
        [tr[tr.fuente == "previa"]] + [tr[tr.fuente == "recolectada"]] * r, ignore_index=True
    ), r


@torch.no_grad()
def logits(modelo, x, disp):
    modelo.eval()
    return torch.cat(
        [modelo(x[i : i + 4096].to(disp)).squeeze(1).cpu() for i in range(0, len(x), 4096)]
    ).numpy()


def nuevo_modelo(mod):
    return E.PoseTCN() if mod == "pose" else modelos.crear_modelo("audio_xdv")


def correr(pliegue, mod, alg, man, datos, disp):
    pct, rondas = CONFIG[(mod, alg)]
    tr, va = man[man.split == "train"], man[man.split == "val"]
    tr, replicas = sobremuestrear(tr, pct)
    hog = {
        int(h): TensorDataset(*datos.tensores(mod, g, espejo=True)) for h, g in tr.groupby("hogar")
    }
    tam = {h: len(d) for h, d in hog.items()}
    val = {f: datos.tensores(mod, g) for f, g in va.groupby("fuente")}
    clientes_ds = {0: ConcatDataset(list(hog.values()))} if alg == "centralizado" else hog
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    clientes = [F.ClienteHogar(h, d, NOMBRE_FED[mod], disp) for h, d in clientes_ds.items()]
    modelo = nuevo_modelo(mod).to(disp)
    params = modelos.obtener_parametros(modelo)
    cfg = {"epocas_locales": 1, "mu": MU if alg == "fedprox" else 0.0}

    def criterio():
        a = {f: roc_auc_score(y.numpy(), logits(modelo, x, disp)) for f, (x, y) in val.items()}
        return float(np.mean([a["previa"], a["recolectada"]])), a

    c0, _ = criterio()
    mejor = {"ronda": 0, "criterio": c0, "params": params, "locales": None}
    historial, t0 = [], time.time()
    for ronda in range(1, rondas + 1):
        res, perd = [], []
        for c in clientes:
            p, n, m = c.fit(params, cfg)
            res.append((p, n))
            perd.append(m["loss"])
        params = aggregate(res)
        modelos.cargar_parametros(modelo, params)
        crit, a = criterio()
        historial.append(
            {
                "ronda": ronda,
                "criterio": crit,
                "auc_val_previa": a["previa"],
                "auc_val_recolectada": a["recolectada"],
                "perdida_local_media": float(np.mean(perd)),
            }
        )
        if crit > mejor["criterio"]:
            mejor = {
                "ronda": ronda,
                "criterio": crit,
                "params": params,
                "locales": {c.hogar: p for c, (p, _) in zip(clientes, res)}
                if alg != "centralizado"
                else None,
            }
    log(
        f"pliegue {pliegue} {mod} {alg}: ronda elegida {mejor['ronda']}/{rondas} (criterio {mejor['criterio']:.3f}), "
        f"réplicas {replicas}, {time.time() - t0:.0f}s"
    )
    return mejor, historial, tam, replicas


def guardar_corrida(ruta, mejor, historial, tam, replicas):
    torch.save(
        {
            "params": mejor["params"],
            "locales": mejor["locales"],
            "ronda": mejor["ronda"],
            "criterio": mejor["criterio"],
            "historial": historial,
            "tam": tam,
            "replicas": replicas,
        },
        ruta,
    )


def evaluar(asign, datos, disp):
    rng = np.random.default_rng(SEMILLA)
    pred, por_pliegue, locales = [], [], []
    for k in range(N_PLIEGUES):
        part = particion(k, asign)
        for mod, alg in CONFIG:
            ruta = SALIDA / "corridas" / f"p{k}_{mod}_{alg}.pt"
            if not ruta.exists():
                continue
            c = torch.load(ruta, weights_only=False)
            man = part["video" if mod == "pose" else "audio"]
            ev = man[man.split.isin(["val", "test"])].reset_index(drop=True)
            x, y = datos.tensores(mod, ev)
            y = y.numpy().astype(int)

            def calibrado(params):
                m = nuevo_modelo(mod)
                modelos.cargar_parametros(m, params)
                L = logits(m.to(disp), x, disp)
                P = np.zeros(len(L))
                for f in ("previa", "recolectada"):
                    v = ((ev.split == "val") & (ev.fuente == f)).to_numpy()
                    s = (ev.fuente == f).to_numpy()
                    P[s] = FU.sigmoid(L[s] / FU.fit_temperature(L[v], y[v]))
                return P

            P = calibrado(c["params"])
            for f in ("previa", "recolectada"):
                t = ((ev.split == "test") & (ev.fuente == f)).to_numpy()
                por_pliegue.append(
                    {
                        "pliegue": k,
                        "modalidad": mod,
                        "algoritmo": alg,
                        "test": f,
                        "ronda": c["ronda"],
                        **FU.metricas(P[t], y[t]),
                    }
                )
            t = ((ev.split == "test") & (ev.fuente == "recolectada")).to_numpy()
            v = ((ev.split == "val") & (ev.fuente == "recolectada")).to_numpy()
            pred.append(
                pd.DataFrame(
                    {
                        "pliegue": k,
                        "modalidad": mod,
                        "algoritmo": alg,
                        "clave": ev.clave[t | v],
                        "split": ev.split[t | v],
                        "p": P[t | v],
                        "y": y[t | v],
                        "grupo_evento": ev.grupo_evento[t | v],
                    }
                )
            )
            for h, p_loc in (c["locales"] or {}).items():  # Modelos locales por hogar
                Pl = calibrado(p_loc)
                for f in ("previa", "recolectada"):
                    tt = ((ev.split == "test") & (ev.fuente == f)).to_numpy()
                    locales.append(
                        {
                            "pliegue": k,
                            "modalidad": mod,
                            "algoritmo": alg,
                            "hogar": h,
                            "test": f,
                            "n_train": c["tam"].get(h, 0),
                            **FU.metricas(Pl[tt], y[tt]),
                        }
                    )
    pred, por_pliegue, locales = pd.concat(pred), pd.DataFrame(por_pliegue), pd.DataFrame(locales)

    # Fusión pose+audio por pliegue (pesos de la val recolectada), sobre el test recolectado
    fusion_pred, fusion_filas = {}, []
    for alg in ("fedavg", "fedprox", "centralizado"):
        partes = []
        for k in range(N_PLIEGUES):
            a = pred[
                (pred.pliegue == k) & (pred.modalidad == "audio") & (pred.algoritmo == alg)
            ].set_index("clave")
            p = pred[
                (pred.pliegue == k) & (pred.modalidad == "pose") & (pred.algoritmo == alg)
            ].set_index("clave")
            if a.empty or p.empty:
                continue
            j = p.join(a[["p"]], rsuffix="_audio", how="inner")
            Pm = np.column_stack([j.p.to_numpy(), j.p_audio.to_numpy(), np.full(len(j), np.nan)])
            v = (j.split == "val").to_numpy()
            w = np.r_[FU.ajustar_pesos(Pm[v][:, :2], j.y.to_numpy()[v]), 0.0]
            pf = FU.fusionar(Pm, np.tile([1.0, 1.0, 0.0], (len(j), 1)), "pesos", w)
            partes.append(
                pd.DataFrame(
                    {
                        "pliegue": k,
                        "p": pf[~v],
                        "y": j.y.to_numpy()[~v],
                        "grupo_evento": j.grupo_evento.to_numpy()[~v],
                    }
                )
            )
            fusion_filas.append(
                {
                    "pliegue": k,
                    "modalidad": "pose+audio",
                    "algoritmo": alg,
                    "test": "recolectada",
                    "peso_video": round(float(w[0]), 3),
                    **FU.metricas(pf[~v], j.y.to_numpy()[~v]),
                }
            )
        if partes:
            fusion_pred[alg] = pd.concat(partes)
    por_pliegue = pd.concat([por_pliegue, pd.DataFrame(fusion_filas)], ignore_index=True)

    # Agrupado: cada ventana recolectada de test una vez
    filas = []
    for alg in ("fedavg", "fedprox", "centralizado"):
        bloques = [
            (
                "audio",
                pred[
                    (pred.modalidad == "audio") & (pred.algoritmo == alg) & (pred.split == "test")
                ],
            ),
            (
                "pose",
                pred[(pred.modalidad == "pose") & (pred.algoritmo == alg) & (pred.split == "test")],
            ),
        ]
        if alg in fusion_pred:
            bloques.append(("pose+audio", fusion_pred[alg]))
        for mod, g in bloques:
            if g.empty:
                continue
            m = FU.metricas(g.p.to_numpy(), g.y.to_numpy())
            ic = FU.bootstrap_ic(g.p.to_numpy(), g.y.to_numpy(), g.grupo_evento.to_numpy(), rng)
            pp = por_pliegue[
                (por_pliegue.modalidad == mod)
                & (por_pliegue.algoritmo == alg)
                & (por_pliegue.test == "recolectada")
            ]
            filas.append(
                {
                    "modalidad": mod,
                    "algoritmo": alg,
                    "n": m["n"],
                    "auc": m["auc"],
                    "auc_ic95": ic["auc_ic95"],
                    "ba": m["ba"],
                    "ba_ic95": ic["ba_ic95"],
                    "f1": m["f1"],
                    "auc_media_pliegues": pp.auc.mean(),
                    "auc_de_pliegues": pp.auc.std(),
                    "pliegues": len(pp),
                }
            )
    agrupado = pd.DataFrame(filas)
    prev = (
        por_pliegue[por_pliegue.test == "previa"]
        .groupby(["modalidad", "algoritmo"])[["auc", "ba"]]
        .agg(["mean", "std"])
    )
    return agrupado, por_pliegue, locales, prev, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo_evaluar", action="store_true")
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    (SALIDA / "corridas").mkdir(parents=True, exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_pl = SALIDA / "pliegues.json"
    if f_pl.exists():
        asign = json.loads(f_pl.read_text(encoding="utf-8"))
    else:
        asign = armar_pliegues()
        f_pl.write_text(json.dumps(asign, indent=1), encoding="utf-8")
    log(
        "Pliegues (grupos): "
        + str({k: sorted(g for g, x in asign.items() if x == k) for k in range(N_PLIEGUES)})
    )
    datos = Datos()
    if not a.solo_evaluar:
        orden = [(m, al) for m in ("audio", "pose") for al in ("centralizado", "fedavg", "fedprox")]
        for k in range(N_PLIEGUES):
            part = particion(k, asign)
            for mod, alg in orden:
                ruta = SALIDA / "corridas" / f"p{k}_{mod}_{alg}.pt"
                if ruta.exists():
                    continue
                man = part["video" if mod == "pose" else "audio"]
                guardar_corrida(ruta, *correr(k, mod, alg, man, datos, disp))
    agrupado, por_pliegue, locales, prev, pred = evaluar(asign, datos, disp)
    agrupado.to_csv(SALIDA / "metricas_agrupadas.csv", index=False)
    por_pliegue.to_csv(SALIDA / "metricas_por_pliegue.csv", index=False)
    locales.to_csv(SALIDA / "modelos_locales_por_hogar.csv", index=False)
    prev.to_csv(SALIDA / "test_previo_media_pliegues.csv")
    pred.to_csv(SALIDA / "predicciones_recolectadas.csv", index=False)
    pd.set_option("display.width", 250)
    print(
        "\nTest recolectado agrupado (cada ventana una vez):\n"
        + agrupado.round(3).to_string(index=False)
    )
    print("\nTest previo (media y DE de los 5 pliegues):\n" + prev.round(3).to_string())
    if not locales.empty:
        loc = (
            locales[locales.test == "recolectada"]
            .groupby(["modalidad", "algoritmo"])[["auc", "ba", "f1"]]
            .agg(["mean", "std", "min", "max"])
        )
        print("\nModelos LOCALES por hogar, test recolectado:\n" + loc.round(3).to_string())
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
