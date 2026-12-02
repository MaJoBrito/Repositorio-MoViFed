"""Estandarización por actor y discretización de etiquetas mediante K-means."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FEATURES_ACTIVACION = ["eda_n_scr", "eda_scr_amp_max", "ppg_hr_mean", "delta_ppg_hr"]


def zscore_por_actor(df, columnas):
    """Estandariza cada característica por actor con desviación poblacional (ddof=0)."""
    df = df.copy()
    for col in columnas:
        df[f"{col}_z"] = df.groupby("actor_id")[col].transform(
            lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else 0.0
        )
    return df


def discretizar_kmeans(indice, n_clases=3, random_state=0):
    """Agrupa el índice y ordena sus clases por centroide creciente."""
    valid = indice.dropna()
    km = KMeans(n_clusters=n_clases, n_init=10, random_state=random_state)
    labels_raw = km.fit_predict(valid.values.reshape(-1, 1))
    orden = np.argsort(km.cluster_centers_.flatten())
    mapa_orden = {c: r for r, c in enumerate(orden)}
    labels_ordenadas = pd.Series(labels_raw, index=valid.index).map(mapa_orden)
    resultado = pd.Series(index=indice.index, dtype="float")
    resultado.loc[valid.index] = labels_ordenadas
    return resultado, km.cluster_centers_.flatten()[orden]
