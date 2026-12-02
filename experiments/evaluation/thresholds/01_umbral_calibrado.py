"""Evalúa umbrales calibrados en los modelos unimodales, la fusión y las comparaciones
local/global.
"""

import argparse
import importlib.util
import json
import random

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/thresholds"
RAIZ = ROOT
SALIDA = AQUI / "salida"
M13 = RAIZ / "experiments/evaluation/metrics"
VC_DIR = RAIZ / "experiments/evaluation/people"
RES6 = RAIZ / "experiments/federated/audio_fisio" / "resultados"

from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "recal12", M13 / "12_recalibrar_umbral_client_drift.py"
)
R12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R12)  # Dividir_val_test (semilla 777) y elegir_umbral, sin copiarlas

FISIO_OFICIALES = {  # Algoritmo y corrida seleccionada para la evaluación por fuente.
    "centralizado": "fisio_K10_a100_t0_r0_centralizado_R50",
    "fedavg": "fisio_K10_a1_t0_r0_fedavg_R50",
    "fedprox": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
}
LOGITS_9 = {"fedavg": "fedavg_a1", "fedprox": "fedprox_a1", "centralizado": "centralizado"}


def fila(p, y, umbral, **extra):
    """Métricas con un umbral cualquiera (se desplaza p para usar metricas_extendidas, que corta en 0.5)."""
    r = metricas_extendidas(np.asarray(p) - umbral + 0.5, np.asarray(y))
    r.pop("matriz_confusion", None)
    r.pop("nombre", None)
    return {**extra, "umbral": round(float(umbral), 3), **r}


from movifed.fusion.umbral_oficial import umbral_optimo_ba  # noqa: E402,F401


def mitad_val_test(p, y, **extra):
    """Selecciona el umbral en una mitad del test y calcula métricas en la otra."""
    iv, it = R12.dividir_val_test(len(p))
    u, adopta = R12.elegir_umbral(p[iv], y[iv])
    return [
        fila(p[it], y[it], 0.5, tipo_umbral="0.5", **extra),
        fila(p[it], y[it], u, tipo_umbral="calibrado", se_adopta=adopta, **extra),
    ]


# A
def parte_a():
    filas = []
    for alg, corrida in FISIO_OFICIALES.items():
        d = np.load(RES6 / f"{corrida}_probs_test.npz")
        filas += mitad_val_test(
            d["probs"],
            d["labels"].astype(int),
            modalidad="fisio",
            algoritmo=alg,
            corrida=corrida,
            metodo_umbral="mitad del test (semilla 777)",
        )
    return pd.DataFrame(filas)


# B
def parte_b():
    fus = pd.read_csv(RAIZ / "experiments/baseline/maestro" / "salida" / "fusion_recolectada.csv")
    y = fus.etiqueta.to_numpy().astype(int)
    val, test = (fus.split == "val").to_numpy(), (fus.split == "test").to_numpy()
    filas = []
    for alg, archivo in LOGITS_9.items():
        L = np.load(RAIZ / "experiments/multimodal/previous" / "logits" / f"{archivo}.npz")[
            "fisio"
        ][fus.fila_fisio.to_numpy()]
        T = FU.fit_temperature(L[val], y[val])
        p = FU.sigmoid(L / T)
        u = umbral_optimo_ba(p[val], y[val])
        extra = dict(
            modalidad="fisio",
            algoritmo=alg,
            fuente="recolectada (maestro, emparejado por clase)",
            temperatura=float(T),
            metodo_umbral="val del maestro",
        )
        filas += [
            fila(p[test], y[test], 0.5, tipo_umbral="0.5", **extra),
            fila(p[test], y[test], u, tipo_umbral="calibrado", **extra),
        ]
    return pd.DataFrame(filas)


# C
def parte_c():
    import experiments.evaluation.people.validacion_cruzada as VC  # noqa: E402
    import movifed.federated.modelos as MOD  # noqa: E402

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datos = VC.Datos()
    asign = json.loads((VC_DIR / "salida" / "pliegues.json").read_text(encoding="utf-8"))
    filas = []
    for k in range(VC.N_PLIEGUES):
        part = VC.particion(k, asign)
        for mod, alg in VC.CONFIG:
            ruta = VC_DIR / "salida" / "corridas" / f"p{k}_{mod}_{alg}.pt"
            if not ruta.exists():
                print(f"falta {ruta}, se omite")
                continue
            c = torch.load(ruta, weights_only=False)
            man = part["video" if mod == "pose" else "audio"]
            ev = man[man.split.isin(["val", "test"])].reset_index(drop=True)
            x, y = datos.tensores(mod, ev)
            y = y.numpy().astype(int)
            modelos_eval = [("global", None, c["params"])] + [
                ("local", h, p) for h, p in (c["locales"] or {}).items()
            ]
            for rol, h, params in modelos_eval:
                m = VC.nuevo_modelo(mod)
                MOD.cargar_parametros(m, params)
                L = VC.logits(m.to(disp), x, disp)
                for f in ("previa", "recolectada"):
                    v = ((ev.split == "val") & (ev.fuente == f)).to_numpy()
                    t = ((ev.split == "test") & (ev.fuente == f)).to_numpy()
                    p = FU.sigmoid(L / FU.fit_temperature(L[v], y[v]))
                    u = umbral_optimo_ba(p[v], y[v])
                    extra = dict(
                        pliegue=k,
                        modalidad=mod,
                        algoritmo=alg,
                        rol=rol,
                        hogar=h,
                        test=f,
                        n_train=c["tam"].get(h, 0) if h is not None else None,
                        metodo_umbral="val de la fuente",
                    )
                    filas += [
                        fila(p[t], y[t], 0.5, tipo_umbral="0.5", **extra),
                        fila(p[t], y[t], u, tipo_umbral="calibrado", **extra),
                    ]
            print(
                f"pliegue {k} {mod} {alg}: global + {len(c['locales'] or {})} locales", flush=True
            )
    return pd.DataFrame(filas)


# D
def parte_d():
    import movifed.federated.federado as F  # noqa: E402

    # El barajado con randperm depende del dispositivo; se conserva la selección de GPU.
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    filas, verif = [], []
    for alg, corrida in (
        ("fedavg", FISIO_OFICIALES["fedavg"]),
        ("fedprox", FISIO_OFICIALES["fedprox"]),
    ):
        # Las referencias requieren 50 rondas explícitas; args_desde utiliza 20 por defecto.
        a = F.args_desde(
            modalidad="fisio",
            K=10,
            alfa=1.0,
            tasa=0.0,
            rep=0,
            algoritmo=alg,
            rondas=50,
            dispositivo=str(disp),
        )
        random.seed(a.semilla)
        np.random.seed(a.semilla)
        torch.manual_seed(a.semilla)
        hogares, test, media, desvio = F.cargar_hogares(a)
        clientes = [F.ClienteHogar(h, d, "fisio", disp, media, desvio) for h, d in hogares.items()]
        modelo = F.crear_modelo("fisio", media, desvio).to(disp)
        params = F.obtener_parametros(modelo)
        cfg = {"epocas_locales": a.epocas_locales, "mu": a.mu if alg == "fedprox" else 0.0}
        for ronda in range(1, a.rondas + 1):
            res = [c.fit(params, cfg)[:2] for c in clientes]
            if ronda == a.rondas:
                locales = {c.hogar: p for c, (p, _) in zip(clientes, res)}
            params = F.aggregate(res)
        tam = {h: len(d) for h, d in hogares.items()}
        for rol, h, p_mod in [("global", None, params)] + [
            ("local", h, p) for h, p in locales.items()
        ]:
            m = F.crear_modelo("fisio", media, desvio).to(disp)
            F.cargar_parametros(m, p_mod)
            _, prob, y = F.evaluar(m, test, disp, F.LOTE["fisio"])
            if rol == "global":
                ref = np.load(RES6 / f"{corrida}_probs_test.npz")["probs"]
                verif.append(
                    {
                        "algoritmo": alg,
                        "dispositivo": disp.type,
                        "max_dif_prob_vs_6": float(np.abs(prob - ref).max()),
                        "decisiones_iguales_a_6_umbral_0.5": float(
                            ((prob > 0.5) == (ref > 0.5)).mean()
                        ),
                    }
                )
            filas += mitad_val_test(
                prob,
                y,
                modalidad="fisio",
                algoritmo=alg,
                rol=rol,
                hogar=h,
                pliegue=0,
                dispositivo=disp.type,
                test="actores reservados (6.)",
                n_train=tam.get(h) if h is not None else None,
                metodo_umbral="mitad del test (semilla 777)",
            )
        print(
            f"fisio {alg}: global + {len(locales)} locales | verificación vs 6.: {verif[-1]}",
            flush=True,
        )
    return pd.DataFrame(filas), pd.DataFrame(verif)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--partes", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D"]
    )
    a = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    if "A" in a.partes:
        parte_a().to_csv(SALIDA / "fisio_oficial_umbral.csv", index=False)
        print("A listo")
    if "B" in a.partes:
        parte_b().to_csv(SALIDA / "fisio_maestro_umbral.csv", index=False)
        print("B listo")
    if "D" in a.partes:
        loc, verif = parte_d()
        loc.to_csv(SALIDA / "fisio_locales_umbral.csv", index=False)
        verif.to_csv(SALIDA / "fisio_locales_verificacion.csv", index=False)
        print("D listo")
    if "C" in a.partes:
        parte_c().to_csv(SALIDA / "locales_umbral.csv", index=False)
        print("C listo")


if __name__ == "__main__":
    main()
