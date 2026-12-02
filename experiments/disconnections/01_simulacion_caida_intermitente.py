"""Simula desconexiones de hogares durante las rondas federadas.

Cada cliente sigue una cadena de Markov; si no hay participantes, se conserva el modelo global.
"""

import argparse
import json
import random
import time

import numpy as np
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/disconnections"
FEDERADO_DIR = ROOT / "experiments/federated/audio_fisio"
import movifed.federated.federado as F  # noqa: E402

SALIDA = AQUI / "salida"


def _patron_markov(hogares, rondas, prob_caer, prob_volver, rng):
    """{hogar: [bool disponible en cada ronda 1..rondas]}. Todos empiezan disponibles."""
    estado = {h: True for h in hogares}
    patron = {h: [] for h in hogares}
    for _ in range(rondas):
        for h in hogares:
            if estado[h]:
                if rng.random() < prob_caer:
                    estado[h] = False
            else:
                if rng.random() < prob_volver:
                    estado[h] = True
            patron[h].append(estado[h])
    return patron


def correr_con_caidas(a):
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    rng = random.Random(a.semilla)
    disp = torch.device(a.dispositivo)
    hogares_ds, test, media, desvio = F.cargar_hogares(a)
    tam = {h: len(d) for h, d in hogares_ds.items()}
    nombres_hogares = sorted(tam)
    print(
        f"[{a.modalidad}] K={a.K} alfa={a.alfa:g} | hogares: {nombres_hogares} | test: {len(test)}",
        flush=True,
    )

    patron = _patron_markov(nombres_hogares, a.rondas, a.prob_caer, a.prob_volver, rng)
    frac_caido = {h: 1 - sum(patron[h]) / a.rondas for h in nombres_hogares}
    print(
        f"  fracción de rondas caído por hogar: { {h: round(v, 2) for h, v in frac_caido.items()} }",
        flush=True,
    )

    clientes = {
        h: F.ClienteHogar(h, hogares_ds[h], a.modalidad, disp, media, desvio, a.num_workers)
        for h in nombres_hogares
    }
    modelo = F.crear_modelo(a.modalidad, media, desvio).to(disp)
    params = F.obtener_parametros(modelo)
    cfg = {"epocas_locales": a.epocas_locales, "mu": a.mu if a.algoritmo == "fedprox" else 0.0}
    historial, t0 = [], time.time()
    for ronda in range(1, a.rondas + 1):
        participan = [h for h in nombres_hogares if patron[h][ronda - 1]]
        m = {"ronda": ronda, "hogares_participantes": participan, "segundos": time.time() - t0}
        if not participan:
            m["ronda_sin_participantes"] = True
            m["perdida_local_media"] = float("nan")
        else:
            resultados, perdidas = [], []
            for h in participan:
                p, n, met = clientes[h].fit(params, cfg)
                resultados.append((p, n))
                perdidas.append(met["loss"])
            params = F.aggregate(resultados)
            F.cargar_parametros(modelo, params)
            m["perdida_local_media"] = float(np.mean(perdidas))
        if ronda % a.eval_cada == 0 or ronda == a.rondas:
            met, probs, y = F.evaluar(modelo, test, disp, F.LOTE[a.modalidad], a.num_workers)
            m.update(met)
        historial.append(m)
        ev = f"BA {m['balanced_accuracy']:.3f}  AUC {m['auc_roc']:.3f}  " if "auc_roc" in m else ""
        print(
            f"  ronda {ronda:>3}/{a.rondas}  disponibles {len(participan)}/{len(nombres_hogares)}  {ev}"
            f"({m['segundos']:.0f}s)",
            flush=True,
        )

    nombre = nombre_corrida(a)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"{nombre}.json").write_text(
        json.dumps(
            {
                "config": {k: v for k, v in vars(a).items()},
                "hogares": nombres_hogares,
                "ejemplos_por_hogar": tam,
                "fraccion_rondas_caido_por_hogar": frac_caido,
                "patron_disponibilidad": patron,  # 1 lista de bool por hogar, para poder graficar/auditar
                "historial": historial,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez(SALIDA / f"{nombre}_probs_test.npz", probs=probs, labels=y)
    print(f"Guardado: {SALIDA / nombre}.*", flush=True)
    return historial


def nombre_corrida(a):
    mu = f"_mu{a.mu:g}" if a.algoritmo == "fedprox" else ""
    return (
        f"{a.modalidad}_K{a.K}_a{a.alfa:g}_pcaer{a.prob_caer:g}_pvolver{a.prob_volver:g}"
        f"_{a.algoritmo}{mu}_R{a.rondas}_s{a.semilla}"
    )


def argumentos(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--modalidad", choices=F.MODALIDADES, required=True)
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--alfa", type=float, default=1.0)
    p.add_argument(
        "--tasa",
        type=float,
        default=0.0,
        help="igual que federado.py: hogares sin la modalidad; "
        "no confundir con la caída intermitente de este script",
    )
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--algoritmo", choices=["fedavg", "fedprox"], default="fedavg")
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--rondas", type=int, default=50)
    p.add_argument("--epocas_locales", type=int, default=1)
    p.add_argument("--semilla", type=int, default=20260926)
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_ventanas_hogar", type=int, default=None)
    p.add_argument("--max_test", type=int, default=None)
    p.add_argument("--eval_cada", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument(
        "--prob_caer",
        type=float,
        default=0.10,
        help="prob. de que un hogar disponible se caiga en la siguiente ronda",
    )
    p.add_argument(
        "--prob_volver",
        type=float,
        default=0.30,
        help="prob. de que un hogar caído vuelva en la siguiente ronda "
        "(tiempo medio caído = 1/esto rondas)",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    correr_con_caidas(argumentos())
