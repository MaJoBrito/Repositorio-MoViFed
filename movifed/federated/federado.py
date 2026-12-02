"""Entrenamiento federado por modalidad con clientes Flower ejecutados secuencialmente.

FedAvg pondera por ejemplos; FedProx añade el gradiente proximal al entrenamiento local. La
fusión se realiza después en cada hogar.
"""

import argparse
import json
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flwr.client import NumPyClient
from flwr.server.strategy.aggregate import aggregate
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader

from movifed.paths import ROOT
import movifed.federated.datos_hogares as D
from movifed.federated.modelos import cargar_parametros, crear_modelo, obtener_parametros

AQUI = ROOT / "experiments/federated/audio_fisio"
SALIDA = AQUI / "resultados"
MODALIDADES = ["audio_xdv", "video", "fisio"]
LOTE = {"video": 6, "fisio": 64, "audio_xdv": 32}  # Mismos lotes que el entrenamiento final
LR = {"video": 1e-3, "fisio": 1e-2, "audio_xdv": 1e-3}
WEIGHT_DECAY = {"video": 1e-4, "fisio": 0.0, "audio_xdv": 0.0}


class ClienteHogar(NumPyClient):
    """Un hogar: entrena localmente el modelo de su modalidad y devuelve pesos + nº de ejemplos."""

    def __init__(
        self, hogar, dataset, modalidad, dispositivo, media=None, desvio=None, num_workers=0
    ):
        self.hogar, self.dataset, self.modalidad, self.num_workers = (
            hogar,
            dataset,
            modalidad,
            num_workers,
        )
        self.dispositivo = dispositivo
        self.modelo = crear_modelo(modalidad, media, desvio).to(dispositivo)

    def get_parameters(self, config):
        return obtener_parametros(self.modelo)

    def _lotes(self, lote):
        """Lotes barajados de una época (mismo esquema que DataLoader(shuffle=True, drop_last=n>lote)).
        Si el dataset cabe en tensores (audio_xdv, fisio) se sube UNA vez a la GPU y los lotes se
        arman ahí; si no (video), un hilo prepara el siguiente lote mientras la GPU entrena el actual."""
        if not hasattr(self, "_xy"):
            t = _tensores(self.dataset)
            self._xy = (
                None
                if t is None
                else (t[0].to(self.dispositivo), t[1].float().to(self.dispositivo))
            )
        n = len(self.dataset)
        if self._xy is not None:
            x, y = self._xy
            perm = torch.randperm(n, device=self.dispositivo)
            fin = (n // lote) * lote if n > lote else n  # Drop_last (BatchNorm exige >= 2 por lote)
            return ((x[perm[i : i + lote]], y[perm[i : i + lote]]) for i in range(0, fin, lote))
        loader = DataLoader(
            self.dataset,
            batch_size=lote,
            shuffle=True,
            drop_last=n > lote,
            num_workers=self.num_workers,
        )
        return loader if self.num_workers > 0 else _en_segundo_plano(loader)

    def fit(self, parameters, config):
        cargar_parametros(self.modelo, parameters)
        self.modelo.train()
        lote = LOTE[self.modalidad]
        opt = torch.optim.Adam(
            self.modelo.parameters(),
            lr=LR[self.modalidad],
            weight_decay=WEIGHT_DECAY[self.modalidad],
        )
        global_ref = [p.detach().clone() for p in self.modelo.parameters()]
        mu, bce, n_lotes = float(config.get("mu", 0.0)), nn.BCEWithLogitsLoss(), 0
        perdida_tot = torch.zeros(
            (), device=self.dispositivo
        )  # Se suma en la GPU: .item() por lote frena
        for _ in range(int(config["epocas_locales"])):
            for x, y in self._lotes(lote):
                if len(y) < 2:
                    continue
                x, y = (
                    x.to(self.dispositivo, non_blocking=True),
                    y.to(self.dispositivo, non_blocking=True),
                )
                loss = bce(self.modelo(x).squeeze(1), y)
                opt.zero_grad()
                loss.backward()
                if mu > 0:  # FedProx: gradiente de (mu/2)||w - w_global||^2
                    with torch.no_grad():
                        grads = [p.grad for p in self.modelo.parameters()]
                        torch._foreach_add_(
                            grads,
                            torch._foreach_sub(list(self.modelo.parameters()), global_ref),
                            alpha=mu,
                        )
                opt.step()
                perdida_tot += loss.detach()
                n_lotes += 1
        return (
            obtener_parametros(self.modelo),
            len(self.dataset),
            {"loss": perdida_tot.item() / max(n_lotes, 1)},
        )


def _tensores(ds):
    """(X, y) completos si el dataset está respaldado por tensores en memoria; si no, None."""
    if isinstance(ds, D.AudioHogarXDV):
        return ds.embs, ds.labels
    if isinstance(ds, D.TablaFisio):
        return ds.x, ds.y
    if isinstance(ds, torch.utils.data.TensorDataset):
        return ds.tensors[0], ds.tensors[1]
    if isinstance(ds, ConcatDataset):
        partes = [_tensores(d) for d in ds.datasets]
        if all(p is not None for p in partes):
            return torch.cat([p[0] for p in partes]), torch.cat([p[1] for p in partes])
    return None


def _en_segundo_plano(iterable, adelanto=3):
    """Itera `iterable` en un hilo aparte (hasta `adelanto` elementos listos). En video, leer y
    preparar los clips (CPU, libera el GIL) se solapa con el entrenamiento en la GPU."""
    q, FIN = queue.Queue(maxsize=adelanto), object()

    def productor():
        try:
            for e in iterable:
                q.put(e)
        except BaseException as err:  # El error se relanza en el hilo principal
            q.put(err)
        q.put(FIN)

    threading.Thread(target=productor, daemon=True).start()
    while (e := q.get()) is not FIN:
        if isinstance(e, BaseException):
            raise e
        yield e


@torch.no_grad()
def evaluar(modelo, dataset_test, dispositivo, lote, num_workers=0):
    modelo.eval()  # En eval el tamaño de lote no cambia el resultado: se usan lotes grandes
    probs, labels = [], []
    lote_eval = 1024 if _tensores(dataset_test) is not None else max(lote, 32)
    loader = DataLoader(dataset_test, batch_size=lote_eval, num_workers=num_workers)
    for x, y in loader if num_workers > 0 else _en_segundo_plano(loader):
        probs.append(torch.sigmoid(modelo(x.to(dispositivo))).squeeze(1).cpu().numpy())
        labels.append(y.numpy())
    p, y = np.concatenate(probs), np.concatenate(labels).astype(int)
    pred = (p > 0.5).astype(int)
    m = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "auc_roc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
    }
    return m, p, y


# Datos por hogar
def cargar_hogares(a):
    """Devuelve ({hogar: Dataset}, Dataset_test, media, desvio) para la modalidad y el escenario."""
    esc = pd.read_csv(D.MANIFIESTOS / "escenarios_modalidades_faltantes.csv")
    sel = esc[(esc.K == a.K) & (esc.tasa_incompletos == a.tasa) & (esc.repeticion == a.rep)]
    if len(sel) == 0:  # ValueError y no SystemExit: así un bucle de corridas no se detiene entero
        raise ValueError(f"Escenario inexistente: K={a.K} tasa={a.tasa} rep={a.rep}")
    # Audio_xdv es la modalidad "audio" con otro modelo: en los escenarios figura como "audio"
    mod_escenario = "audio" if a.modalidad == "audio_xdv" else a.modalidad
    excluidos = set(sel[sel.modalidad_faltante == mod_escenario].hogar)
    tope = a.max_ventanas_hogar

    if a.modalidad == "audio_xdv":
        man = pd.read_csv(D.MANIFIESTOS / f"audio_xdv_K{a.K}_alfa{a.alfa:g}.csv")
        idx = D.indice_audio_xdv().set_index("archivo")
        man = man.join(idx[["offset"]], on="archivo")
        hog = {
            h: D.AudioHogarXDV(g, tope, a.semilla)
            for h, g in man.groupby("hogar")
            if h not in excluidos
        }
        test = D.audio_xdv_test(a.max_test)
        return hog, test, None, None
    if a.modalidad == "video":
        man = pd.read_csv(D.MANIFIESTOS / f"video_K{a.K}_alfa{a.alfa:g}.csv")
        hog = {
            h: D.video_hogar(list(g.archivo), tope, a.semilla)
            for h, g in man.groupby("hogar")
            if h not in excluidos
        }
        return hog, D.video_test(a.max_test), None, None
    # Fisiológico: un hogar por sujeto (o grupo de sujetos fusionados)
    tabla = D.fisio_tabla()
    man = pd.read_csv(D.MANIFIESTOS / f"fisio_K{a.K}.csv")
    entrenamiento = tabla[tabla.actor_id.isin(man.actor_id)]
    media, desvio = (
        entrenamiento[D.FISIO_FEATURES].mean().values,
        entrenamiento[D.FISIO_FEATURES].std().values,
    )
    hog = {}
    for h, g in man.groupby("hogar"):
        if h in excluidos:
            continue
        t = tabla[tabla.actor_id.isin(g.actor_id)]
        hog[h] = D.TablaFisio(t[D.FISIO_FEATURES].values, t["riesgo_bin_true"].values)
    t = tabla[tabla.actor_id.isin(D.P.ACTORES_TEST)]
    return hog, D.TablaFisio(t[D.FISIO_FEATURES].values, t["riesgo_bin_true"].values), media, desvio


# Bucle federado
def correr(a):
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    disp = torch.device(a.dispositivo)
    hogares, test, media, desvio = cargar_hogares(a)
    tam = {h: len(d) for h, d in hogares.items()}
    print(
        f"[{a.modalidad}] K={a.K} alfa={a.alfa:g} tasa={a.tasa} rep={a.rep} | hogares que participan: "
        f"{sorted(tam)} | ejemplos por hogar: {tam} | test: {len(test)}",
        flush=True,
    )
    if a.algoritmo == "centralizado":  # Línea base: todos los datos juntos, un solo cliente
        hogares = {0: ConcatDataset(list(hogares.values()))}
    clientes = [
        ClienteHogar(h, d, a.modalidad, disp, media, desvio, a.num_workers)
        for h, d in hogares.items()
    ]
    modelo = crear_modelo(a.modalidad, media, desvio).to(disp)
    params = obtener_parametros(modelo)
    cfg = {"epocas_locales": a.epocas_locales, "mu": a.mu if a.algoritmo == "fedprox" else 0.0}
    historial, t0 = [], time.time()
    for ronda in range(1, a.rondas + 1):
        resultados, perdidas = [], []
        for c in clientes:
            p, n, met = c.fit(params, cfg)
            resultados.append((p, n))
            perdidas.append(met["loss"])
        params = aggregate(resultados)  # FedAvg ponderado por número de ejemplos
        cargar_parametros(modelo, params)
        m = {
            "ronda": ronda,
            "perdida_local_media": float(np.mean(perdidas)),
            "segundos": time.time() - t0,
        }
        if (
            ronda % a.eval_cada == 0 or ronda == a.rondas
        ):  # Evaluar todas las rondas es caro en video
            met, probs, y = evaluar(modelo, test, disp, LOTE[a.modalidad], a.num_workers)
            m.update(met)
        historial.append(m)
        ev = (
            f"BA {m['balanced_accuracy']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc_roc']:.3f}  "
            if "auc_roc" in m
            else ""
        )
        print(
            f"  ronda {ronda:>3}/{a.rondas}  {ev}pérdida local {m['perdida_local_media']:.3f}  ({m['segundos']:.0f}s)",
            flush=True,
        )
    nombre = nombre_corrida(a)
    salida = Path(a.salida) if a.salida else SALIDA
    salida.mkdir(parents=True, exist_ok=True)
    (salida / f"{nombre}.json").write_text(
        json.dumps(
            {
                "config": {k: v for k, v in vars(a).items()},
                "ejemplos_por_hogar": tam,
                "hogares_participantes": sorted(tam),
                "historial": historial,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez(salida / f"{nombre}_probs_test.npz", probs=probs, labels=y)
    torch.save(modelo.state_dict(), salida / f"{nombre}_modelo_global.pt")
    print(f"Guardado: {salida / nombre}.*", flush=True)
    return historial


def nombre_corrida(a):
    mu = f"_mu{a.mu:g}" if a.algoritmo == "fedprox" else ""
    return (
        f"{a.modalidad}_K{a.K}_a{a.alfa:g}_t{a.tasa:g}_r{a.rep}_{a.algoritmo}{mu}_R{a.rondas}"
        f"{'_prueba' if a.prueba else ''}"
    )


def argumentos(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--modalidad", choices=MODALIDADES, default=None)
    p.add_argument("--K", type=int, default=10)
    p.add_argument(
        "--alfa", type=float, default=1.0, help="Dirichlet (audio/video); ignorado en fisio"
    )
    p.add_argument("--tasa", type=float, default=0.0, help="fracción de hogares incompletos")
    p.add_argument(
        "--rep", type=int, default=0, help="repetición del escenario de modalidades faltantes"
    )
    p.add_argument("--algoritmo", choices=["fedavg", "fedprox", "centralizado"], default="fedavg")
    p.add_argument("--mu", type=float, default=0.01, help="coeficiente proximal de FedProx")
    p.add_argument("--rondas", type=int, default=20)
    p.add_argument("--epocas_locales", type=int, default=1)
    p.add_argument("--semilla", type=int, default=20260926)
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--max_ventanas_hogar", type=int, default=None, help="submuestreo por hogar (pruebas)"
    )
    p.add_argument("--max_test", type=int, default=None, help="submuestreo del test (pruebas)")
    p.add_argument(
        "--prueba", action="store_true", help="humo rápido: 40 ventanas por hogar, 60 de test"
    )
    p.add_argument(
        "--eval_cada", type=int, default=1, help="evaluar en el test cada N rondas (y en la última)"
    )
    p.add_argument(
        "--num_workers", type=int, default=0, help="hilos de carga de datos (útil en video)"
    )
    p.add_argument(
        "--salida", default=None, help="carpeta de resultados (por defecto ./resultados)"
    )
    a = p.parse_args(argv)
    if argv != [] and a.modalidad is None:
        p.error("--modalidad es obligatorio")
    if a.prueba:
        a.max_ventanas_hogar, a.max_test = a.max_ventanas_hogar or 40, a.max_test or 60
    return a


def args_desde(**kw):
    """Argumentos con los valores por defecto, sobrescritos por kw (uso desde el notebook)."""
    a = argumentos([])
    for k, v in kw.items():
        setattr(a, k, v)
    if a.prueba:
        a.max_ventanas_hogar, a.max_test = a.max_ventanas_hogar or 40, a.max_test or 60
    return a


if __name__ == "__main__":
    correr(argumentos())
