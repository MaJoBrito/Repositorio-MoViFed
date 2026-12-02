"""Reevalúa checkpoints locales y globales y contrasta las métricas con las tablas de referencia."""

import sys

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/evaluation/metrics"
RAIZ = ROOT
VC_DIR = RAIZ / "experiments/evaluation/people"
from movifed.evaluation.extendidas import guardar, metricas_extendidas  # noqa: E402

SALIDA = AQUI / "salida"
TOLERANCIA = 0.01  # Tolerancia al comparar BA/F1/AUC con las tablas de referencia.


def _verificar_entorno():
    movifed = CACHE_ROOT
    faltan = []
    if not (movifed / "esqueletos" / "caracteristicas.npy").exists():
        faltan.append(str(movifed / "esqueletos" / "caracteristicas.npy"))
    if not (VC_DIR / "salida" / "corridas").exists():
        faltan.append(str(VC_DIR / "salida" / "corridas"))
    if faltan:
        print("FALTA el entorno/caché local necesario. Corre esto en la máquina con GPU donde")
        print("ya se corrió `experiments/evaluation/people/validacion_cruzada.py`. Falta:")
        for f in faltan:
            print(f"  - {f}")
        sys.exit(1)


def main():
    _verificar_entorno()
    import experiments.evaluation.people.validacion_cruzada as VC  # noqa: E402
    import movifed.fusion.fusion as FU  # noqa: E402
    import movifed.federated.modelos as MOD  # noqa: E402

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datos = VC.Datos()
    # Se usan los pliegues YA guardados (no se recalculan) para garantizar exactamente la misma
    # Partición con la que se entrenaron los checkpoints -- más seguro que volver a correr
    # Armar_pliegues(), aunque sea determinista con la misma semilla.
    import json

    asign = json.loads((VC_DIR / "salida" / "pliegues.json").read_text(encoding="utf-8"))

    filas_globales, filas_locales = [], []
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

            def calibrado(params):
                m = VC.nuevo_modelo(mod)
                MOD.cargar_parametros(m, params)
                L = VC.logits(m.to(disp), x, disp)
                P = np.zeros(len(L))
                for f in ("previa", "recolectada"):
                    v = ((ev.split == "val") & (ev.fuente == f)).to_numpy()
                    s = (ev.fuente == f).to_numpy()
                    P[s] = FU.sigmoid(L[s] / FU.fit_temperature(L[v], y[v]))
                return P

            P_global = calibrado(c["params"])
            for f in ("previa", "recolectada"):
                t = ((ev.split == "test") & (ev.fuente == f)).to_numpy()
                nombre = f"local_global_p{k}_{mod}_{alg}_{f}"
                r = metricas_extendidas(P_global[t], y[t], nombre=nombre)
                r.update({"pliegue": k, "modalidad": mod, "algoritmo": alg, "test": f})
                guardar(r, SALIDA / "json" / "globales_por_pliegue")
                filas_globales.append(r)

            for h, p_loc in (c["locales"] or {}).items():
                P_loc = calibrado(p_loc)
                for f in ("previa", "recolectada"):
                    t = ((ev.split == "test") & (ev.fuente == f)).to_numpy()
                    nombre = f"local_hogar{h}_p{k}_{mod}_{alg}_{f}"
                    r = metricas_extendidas(P_loc[t], y[t], nombre=nombre)
                    r.update(
                        {
                            "pliegue": k,
                            "modalidad": mod,
                            "algoritmo": alg,
                            "hogar": h,
                            "test": f,
                            "n_train": c["tam"].get(h, 0),
                        }
                    )
                    # Las métricas locales se guardan en una tabla; se omiten las figuras individuales.
                    filas_locales.append(r)

    tabla_g = pd.DataFrame(filas_globales).drop(columns="matriz_confusion")
    tabla_l = pd.DataFrame(filas_locales).drop(columns="matriz_confusion")
    tabla_g.to_csv(SALIDA / "08_globales_por_pliegue_extendido.csv", index=False)
    tabla_l.to_csv(SALIDA / "08_modelos_locales_extendido.csv", index=False)

    print("\n=== Recall de los modelos GLOBALES por pliegue (lo que faltaba) ===")
    pd.set_option("display.width", 220)
    print(
        tabla_g.groupby(["modalidad", "algoritmo", "test"])[["ba", "f1", "auc", "recall_clase1"]]
        .mean()
        .round(3)
        .to_string()
    )

    _verificar_contra_publicado(tabla_g, tabla_l)
    print(f"\nGuardado en {SALIDA}")


def _verificar_contra_publicado(tabla_g, tabla_l):
    """Contrasta BA, F1 y AUC con las métricas de referencia y señala las discrepancias."""
    print("""
=== Verificación contra experiments/evaluation/people/salida/ ===""")
    ok = True
    pub_g = pd.read_csv(VC_DIR / "salida" / "metricas_por_pliegue.csv")
    for _, r in tabla_g.iterrows():
        m = pub_g[
            (pub_g.pliegue == r.pliegue)
            & (pub_g.modalidad == r.modalidad)
            & (pub_g.algoritmo == r.algoritmo)
            & (pub_g.test == r.test)
        ]
        if m.empty:
            continue
        for col in ("ba", "f1", "auc"):
            dif = abs(float(m[col].iloc[0]) - r[col])
            if dif > TOLERANCIA:
                ok = False
                print(
                    f"  ERROR: pliegue {r.pliegue} {r.modalidad} {r.algoritmo} {r.test}: "
                    f"{col} publicado={m[col].iloc[0]:.3f} vs. recalculado={r[col]:.3f} (dif={dif:.3f})"
                )
    pub_l = pd.read_csv(VC_DIR / "salida" / "modelos_locales_por_hogar.csv")
    for _, r in tabla_l.iterrows():
        m = pub_l[
            (pub_l.pliegue == r.pliegue)
            & (pub_l.modalidad == r.modalidad)
            & (pub_l.algoritmo == r.algoritmo)
            & (pub_l.hogar == r.hogar)
            & (pub_l.test == r.test)
        ]
        if m.empty:
            continue
        for col in ("ba", "f1", "auc"):
            dif = abs(float(m[col].iloc[0]) - r[col])
            if dif > TOLERANCIA:
                ok = False
                print(
                    f"  ERROR: hogar {r.hogar} pliegue {r.pliegue} {r.modalidad} {r.algoritmo} {r.test}: "
                    f"{col} publicado={m[col].iloc[0]:.3f} vs. recalculado={r[col]:.3f} (dif={dif:.3f})"
                )
    if ok:
        print(
            "  OK: BA/F1/AUC recalculados coinciden con lo ya publicado (tolerancia "
            f"{TOLERANCIA}). El recall nuevo es comparable con las otras tres cifras."
        )
    else:
        print(
            "\n  NO reportar el recall todavía: hay discrepancias arriba. Revisar antes de usar estos números."
        )


if __name__ == "__main__":
    main()
