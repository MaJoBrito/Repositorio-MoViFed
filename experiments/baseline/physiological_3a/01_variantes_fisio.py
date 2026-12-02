"""Compara variantes de etiquetado y entradas del clasificador fisiológico.

La variante 3A excluye las cuatro características usadas para construir la etiqueta A. El
K-means de A se ajusta solo con los actores de entrenamiento.
"""

import importlib.util
import random

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from torch.utils.data import ConcatDataset

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/baseline/physiological_3a"
RAIZ = ROOT
# Este motor conserva el barajado utilizado por la referencia fisiológica.


# Cambiar de motor modifica el muestreo de los lotes y las probabilidades.
import movifed.federated.physiological.federado as FED  # noqa: E402
import movifed.federated.physiological.datos_hogares as D  # noqa: E402
from movifed.evaluation.extendidas import metricas_extendidas  # noqa: E402

D.MANIFIESTOS = (
    RAIZ / "experiments/preprocessing/homes" / "manifiestos"
)  # Particiones de hogares de la referencia fisiológica.


def _cargar(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


import movifed.modalities.physiological.labels as V23

R12 = _cargar("r12", ROOT / "experiments/evaluation/metrics/12_recalibrar_umbral_client_drift.py")

FISIO = DATA_ROOT / "senales_fisiologicas/modelos_y_features" / "SEÑALES_FISIO"
SALIDA = AQUI / "salida"
F11 = D.FISIO_FEATURES
ETIQ4 = V23.FEATURES_ACTIVACION
F7 = [f for f in F11 if f not in ETIQ4]
ACT_TEST = D.P.ACTORES_TEST
SEMILLA, RONDAS = 20260926, 50
VENTANA_EXTRA_S = 5.0


def kmeans_entrenamiento(indice, es_train):
    """Ajusta K-means con entrenamiento y asigna los índices al centroide más cercano.
    Las clases se ordenan por centroide: 0 baja, 1 media y 2 alta."""
    ok = indice.notna()
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(
        indice[ok & es_train].values.reshape(-1, 1)
    )
    orden = np.argsort(km.cluster_centers_.flatten())
    mapa = {c: r for r, c in enumerate(orden)}
    clase = pd.Series(np.nan, index=indice.index)
    clase[ok] = pd.Series(km.predict(indice[ok].values.reshape(-1, 1)), index=indice[ok].index).map(
        mapa
    )
    return clase, km.cluster_centers_.flatten()[orden]


def etiquetas(d):
    es_train = ~d.actor_id.isin(ACT_TEST)
    out = pd.DataFrame(index=d.index)
    # Original (recalculada con la celda 16 para comprobar que coincide con el archivo)
    r = V23.zscore_por_actor(d[["actor_id"] + ETIQ4], ETIQ4)
    ind_orig = r[[f"{c}_z" for c in ETIQ4]].mean(axis=1)
    out["clase_orig_recalc"], cent_o = V23.discretizar_kmeans(ind_orig)
    # A: z por actor (igual), K-means solo con entrenamiento
    out["indice_A"] = ind_orig
    out["clase_A"], cent_a = kmeans_entrenamiento(ind_orig, es_train)
    # B: z con media/DE de los actores de entrenamiento, aplicada a todos
    zb = pd.DataFrame(
        {c: (d[c] - d.loc[es_train, c].mean()) / d.loc[es_train, c].std(ddof=0) for c in ETIQ4}
    )
    out["indice_B"] = zb.mean(axis=1)
    out["clase_B"], cent_b = kmeans_entrenamiento(out["indice_B"], es_train)
    for k in ("orig_recalc", "A", "B"):
        out[f"y_{k}"] = (out[f"clase_{k}"] == 2).astype(float).where(out[f"clase_{k}"].notna())
    return out, {"orig": cent_o, "A": cent_a, "B": cent_b}


def entrenar(tabla, columnas, etiqueta, algoritmo):
    """Réplica de FED.correr para el fisiológico con una tabla, columnas y etiqueta dadas."""
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    disp = torch.device("cpu")
    man = pd.read_csv(D.MANIFIESTOS / "fisio_K10.csv")
    entrenamiento = tabla[tabla.actor_id.isin(man.actor_id)]
    media, desvio = entrenamiento[columnas].mean().values, entrenamiento[columnas].std().values
    hog = {}
    for h, g in man.groupby("hogar"):
        t = tabla[tabla.actor_id.isin(g.actor_id)]
        hog[h] = D.TablaFisio(t[columnas].values, t[etiqueta].values)
    t = tabla[tabla.actor_id.isin(ACT_TEST)]
    test = D.TablaFisio(t[columnas].values, t[etiqueta].values)
    if algoritmo == "centralizado":
        hog = {0: ConcatDataset(list(hog.values()))}
    clientes = [FED.ClienteHogar(h, ds, "fisio", disp, media, desvio) for h, ds in hog.items()]
    modelo = FED.crear_modelo("fisio", media, desvio).to(disp)
    params = FED.obtener_parametros(modelo)
    cfg = {"epocas_locales": 1, "mu": 0.0}
    for _ in range(RONDAS):
        res = []
        for c in clientes:
            p, n, _ = c.fit(params, cfg)
            res.append((p, n))
        params = FED.aggregate(res)
        FED.cargar_parametros(modelo, params)
        # Se evalúa cada ronda (eval_cada=1). Crear el DataLoader consume el generador aleatorio
        # global y cambia el barajado de la ronda siguiente; se conserva esa evaluación.
        # Las predicciones intermedias no intervienen en la selección del modelo.
        _, probs, y = FED.evaluar(modelo, test, disp, FED.LOTE["fisio"])
    return probs, y, {h: len(ds) for h, ds in hog.items()}


def fila(p, y, umbral, **extra):
    r = metricas_extendidas(np.asarray(p) - umbral + 0.5, np.asarray(y))
    r.pop("matriz_confusion", None)
    r.pop("nombre", None)
    return {**extra, "umbral": round(float(umbral), 3), **r}


def main():
    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "probs").mkdir(exist_ok=True)
    d = pd.read_csv(FISIO / "dataset_etiquetado_v2.csv")
    f = pd.read_csv(FISIO / "features_fisio.csv")
    lab, cent = etiquetas(d)
    d = pd.concat([d, lab], axis=1)
    lineas = []

    # Comprobaciones de partida
    ambos = d.clase_activacion_num.notna()
    lineas.append(
        f"etiqueta original recalculada == clase_activacion_num del archivo: "
        f"{int((d.clase_orig_recalc[ambos] == d.clase_activacion_num[ambos]).sum())} de {int(ambos.sum())}"
    )
    con_scr = d[F11].notna().all(axis=1)
    base = d[con_scr].reset_index(drop=True)
    iguales = (
        np.allclose(base[F11].values, f[F11].values, equal_nan=False)
        and (base.actor_id.values == f.actor_id.values).all()
    )
    lineas.append(
        f"filas sin vacíos en las 11 = features_fisio.csv (mismas filas y orden): {bool(iguales)} ({len(base)} filas)"
    )
    lineas.append(
        f"riesgo_bin_true == (clase_activacion_num == 2): {bool((f.riesgo_bin_true.values == (base.clase_activacion_num.values == 2)).all())}"
    )
    lineas.append(
        f"centroides K-means  original {np.round(cent['orig'], 4)}  A {np.round(cent['A'], 4)}  B {np.round(cent['B'], 4)}"
    )
    for k in ("A", "B"):
        m = base[f"y_{k}"].notna()
        cambian = int((base.loc[m, f"y_{k}"] != f.riesgo_bin_true[m]).sum())
        lineas.append(
            f"etiqueta {k} en las 2 876 frases: positivas {int(base[f'y_{k}'].sum())} "
            f"(original {int(f.riesgo_bin_true.sum())}); cambian {cambian}; vacías {int((~m).sum())}"
        )
        for s, g in base.groupby(base.actor_id.isin(ACT_TEST).map({True: "test", False: "train"})):
            lineas.append(
                f"    {s}: prevalencia {k} {g[f'y_{k}'].mean():.4f}  original {g.clase_activacion_num.eq(2).mean():.4f}"
            )
    base["y_orig"] = f.riesgo_bin_true.values.astype(float)

    # Variante 4: frases sin SCR cuya única falta es la latencia
    sin = d[(d.eda_n_scr == 0)].copy()
    sin["eda_scr_latency"] = (sin.end_sec_signal - sin.start_sec_signal) + VENTANA_EXTRA_S
    completas = sin[F7].notna().all(axis=1)
    lineas.append(
        f"frases sin SCR: {len(sin)}; con las 7 entradas completas tras imputar la latencia: "
        f"{int(completas.sum())}; se excluyen {int((~completas).sum())} (vacíos en "
        f"{sorted(c for c in F7 if sin.loc[~completas, c].isna().any())})"
    )
    sin = sin[completas]
    base["sin_scr"] = 0.0
    sin["sin_scr"] = 1.0
    con_sin = pd.concat([base, sin], ignore_index=True)

    variantes = [("1_original", base, F11, "y_orig")]
    for k in ("A", "B"):
        variantes += [
            (f"2{k}_etiqueta_corregida", base, F11, f"y_{k}"),
            (f"3{k}_sin_4_de_la_etiqueta", base, F7, f"y_{k}"),
            (f"4{k}_con_frases_sin_scr", con_sin, F7 + ["sin_scr"], f"y_{k}"),
        ]
    filas = []
    for nombre, tabla, cols, etq in variantes:
        tabla = tabla[tabla[etq].notna()]
        for alg in ("centralizado", "fedavg"):
            p, y, tam = entrenar(tabla, cols, etq, alg)
            corr = f"{nombre}_{alg}"
            np.savez(SALIDA / "probs" / f"{corr}.npz", probs=p, labels=y)
            extra = dict(
                variante=nombre,
                algoritmo=alg,
                entradas=len(cols),
                filas_train=int(sum(tam.values())),
                filas_test=len(y),
                prevalencia_test=round(float(y.mean()), 4),
            )
            filas.append(fila(p, y, 0.5, evaluacion="test completo, umbral 0.5", **extra))
            iv, it = R12.dividir_val_test(len(p))
            u, _ = R12.elegir_umbral(p[iv], y[iv])
            filas.append(
                fila(p[it], y[it], 0.5, evaluacion="mitad de test (777), umbral 0.5", **extra)
            )
            filas.append(
                fila(p[it], y[it], u, evaluacion="mitad de test (777), umbral calibrado", **extra)
            )
            r = filas[-3]
            print(f"{corr:<40} AUC {r['auc']:.4f}  BA {r['ba']:.4f}  F1 {r['f1']:.4f}", flush=True)
    met = pd.DataFrame(filas)
    met.to_csv(SALIDA / "metricas.csv", index=False)
    d[
        [
            "actor_id",
            "phrase_id",
            "eda_n_scr",
            "clase_activacion_num",
            "clase_orig_recalc",
            "indice_A",
            "clase_A",
            "indice_B",
            "clase_B",
            "y_A",
            "y_B",
        ]
    ].to_csv(SALIDA / "etiquetas.csv", index=False)
    (SALIDA / "resumen.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
