"""Limpieza de paquetes EmotiBit y filtrado de EDA/PPG a su frecuencia nativa."""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

TAGS_INTERES = ["EA", "EL", "PG", "PR", "PI"]


# PARSEO ROBUSTO DEL CSV CRUDO (fila por fila, DataLength variable)
def parse_emotibit_csv(filepath, tags_interes):
    data = defaultdict(lambda: {"timestamps": [], "values": []})
    t0_global = None

    with open(filepath, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                timestamp = float(row[0])
                data_length = int(row[2])
                type_tag = row[3].strip()
            except (ValueError, IndexError):
                continue

            if t0_global is None or timestamp < t0_global:
                t0_global = timestamp

            if type_tag not in tags_interes:
                continue

            values_raw = row[6 : 6 + data_length]
            values = []
            ok = True
            for v in values_raw:
                v = v.strip()
                try:
                    values.append(float(v))
                except ValueError:
                    ok = False
                    break
            if not ok or len(values) == 0:
                continue

            data[type_tag]["timestamps"].append(timestamp)
            data[type_tag]["values"].append(values)

    return data, t0_global


def expandir_muestras(entradas_paquete, fs_hint=None):
    all_ts, all_vals = [], []
    for ts, vals in entradas_paquete:
        n = len(vals)
        if fs_hint and n > 1:
            dt_ms = 1000.0 / fs_hint
            sample_ts = [ts - (n - 1 - i) * dt_ms for i in range(n)]
        else:
            sample_ts = [ts] * n
        all_ts.extend(sample_ts)
        all_vals.extend(vals)
    return np.array(all_ts), np.array(all_vals)


def calcular_fs_real(timestamps, n_muestras_total):
    if len(timestamps) < 2:
        return None
    duracion_s = (timestamps[-1] - timestamps[0]) / 1000.0
    if duracion_s <= 0:
        return None
    return n_muestras_total / duracion_s


# Funciones de filtrado digital
def filtro_pasa_bajas(data, cutoff, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low", analog=False)
    return filtfilt(b, a, data)


def filtro_pasa_banda(data, lowcut, highcut, fs, order=2):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band", analog=False)
    return filtfilt(b, a, data)


# Procesamiento por señal
def procesar_tag(data, tag, t0_global, tipo_filtro, **filtro_kwargs):
    if tag not in data or len(data[tag]["timestamps"]) == 0:
        return pd.DataFrame(), None

    paquetes = list(zip(data[tag]["timestamps"], data[tag]["values"]))
    paquetes.sort(key=lambda p: p[0])

    n_muestras_total = sum(len(v) for _, v in paquetes)
    ts_paquetes = [p[0] for p in paquetes]
    fs_estimada = calcular_fs_real(ts_paquetes, n_muestras_total)
    if fs_estimada is None or fs_estimada <= 0:
        return pd.DataFrame(), None

    ts, vals = expandir_muestras(paquetes, fs_hint=fs_estimada)

    orden = np.argsort(ts)
    ts, vals = ts[orden], vals[orden]

    if len(vals) < 10:
        return pd.DataFrame(), fs_estimada

    if tipo_filtro == "pasa_bajas":
        clean = filtro_pasa_bajas(vals, fs=fs_estimada, **filtro_kwargs)
    else:
        clean = filtro_pasa_banda(vals, fs=fs_estimada, **filtro_kwargs)

    df_res = pd.DataFrame(
        {
            "Time_Sec": (ts - t0_global) / 1000.0,
            "Value": vals,
            "Clean_Value": clean,
        }
    )
    return df_res, fs_estimada


# VISUALIZACIÓN: crudo vs. limpio (opcional)
def graficar_crudo_vs_limpio(señales, nombre_archivo):
    señales_validas = [(nombre, df) for nombre, df in señales if not df.empty]
    if not señales_validas:
        print("      No hay señales para graficar.")
        return

    n = len(señales_validas)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.8 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax_crudo, (nombre, df) in zip(axes, señales_validas):
        ax_limpio = ax_crudo.twinx()
        (l1,) = ax_crudo.plot(
            df["Time_Sec"], df["Value"], color="gray", alpha=0.5, linewidth=0.7, label="Crudo"
        )
        (l2,) = ax_limpio.plot(
            df["Time_Sec"],
            df["Clean_Value"],
            color="tab:blue",
            linewidth=0.8,
            label="Limpio (filtrado)",
        )
        ax_crudo.set_title(f"{nombre_archivo} — {nombre}")
        ax_crudo.set_xlabel("Tiempo (s)")
        ax_crudo.set_ylabel("Amplitud cruda", color="gray")
        ax_limpio.set_ylabel("Amplitud limpia", color="tab:blue")
        ax_crudo.tick_params(axis="y", labelcolor="gray")
        ax_limpio.tick_params(axis="y", labelcolor="tab:blue")
        ax_crudo.grid(True, alpha=0.3)
        ax_crudo.legend(handles=[l1, l2], loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()
    plt.close(fig)
