"""Recalcula características EDA/PPG y las contrasta con la tabla externa.

Requiere los tiempos start_sec_signal y end_sec_signal de los eventos alineados.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from movifed.paths import DATA_ROOT

AQUI = DATA_ROOT / "senales_fisiologicas/comprobaciones"
DATASET = (
    DATA_ROOT
    / "senales_fisiologicas/modelos_y_features"
    / "SEÑALES_FISIO"
    / "dataset_etiquetado_v2.csv"
)
F11 = [
    "eda_scl_mean",
    "eda_scl_slope",
    "eda_n_scr",
    "eda_scr_amp_mean",
    "eda_scr_amp_max",
    "eda_scr_latency",
    "ppg_hr_mean",
    "ppg_hr_max",
    "ppg_rmssd",
    "delta_eda_scl",
    "delta_ppg_hr",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eda", required=True)
    ap.add_argument("--ppg", required=True)
    ap.add_argument("--sufijo", default="", help="sufijo de los CSV de salida, p. ej. _con_LIMPIA")
    args = ap.parse_args(argv)

    from movifed.modalities.physiological.features import (
        load_signals,
        detect_session_scr,
        detect_session_ppg_peaks,
        eda_window_features,
        ppg_window_features,
        POST_WINDOW,
        BASELINE_WINDOW,
        MIN_SESSION_PHASIC_STD,
    )

    AQUI.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATASET)
    filas, sesiones = [], []
    for (a, e), g in d.groupby(["actor_id", "emotion_code"]):
        s = f"{a:02d}_{e:02d}"
        eda, ppg, fs_eda, fs_ppg = load_signals(
            Path(args.eda) / f"{s}_01_01.csv", Path(args.ppg) / f"{s}_01_02.csv"
        )
        scr_t, scr_a = detect_session_scr(eda, fs_eda)
        pk = detect_session_ppg_peaks(ppg, fs_ppg)
        sesiones.append(
            {
                "sesion": s,
                "fs_eda": fs_eda,
                "fs_ppg": fs_ppg,
                "std_fasico": float(np.std(eda["EDA_Phasic"])),
                "baja_calidad": float(np.std(eda["EDA_Phasic"])) < MIN_SESSION_PHASIC_STD,
                "duracion_s": float(min(eda.Time_Sec.values[-1], ppg.Time_Sec.values[-1])),
            }
        )
        for i, ev in g.iterrows():
            t_start, t_end = ev["start_sec_signal"], ev["end_sec_signal"]
            resp_t0, resp_t1 = t_start, t_end + POST_WINDOW
            base_t0, base_t1 = max(0, t_start - BASELINE_WINDOW), t_start
            r = eda_window_features(eda, resp_t0, resp_t1, scr_t, scr_a)
            b = eda_window_features(eda, base_t0, base_t1, scr_t, scr_a)
            pr, pb = (
                ppg_window_features(resp_t0, resp_t1, pk),
                ppg_window_features(base_t0, base_t1, pk),
            )
            filas.append(
                {
                    "idx": i,
                    **r,
                    **pr,
                    "delta_eda_scl": r["eda_scl_mean"] - b["eda_scl_mean"],
                    "delta_ppg_hr": pr["ppg_hr_mean"] - pb["ppg_hr_mean"],
                }
            )
    n = pd.DataFrame(filas).set_index("idx").loc[d.index]
    ses = pd.DataFrame(sesiones)
    print(
        f"{len(ses)} sesiones; fs EDA {ses.fs_eda.min():.2f}-{ses.fs_eda.max():.2f} Hz, PPG {ses.fs_ppg.min():.2f}-{ses.fs_ppg.max():.2f} Hz; "
        f"sesiones que serían 'baja calidad' con estas señales: {int(ses.baja_calidad.sum())}"
    )
    filas_cmp = []
    for c in F11:
        a, b = d[c].to_numpy(float), n[c].to_numpy(float)
        ambos = ~np.isnan(a) & ~np.isnan(b)
        igual = ambos & np.isclose(a, b, rtol=1e-9, atol=1e-9)
        filas_cmp.append(
            {
                "caracteristica": c,
                "con_valor_en_ambos": int(ambos.sum()),
                "identicas": int(igual.sum()),
                "pct_identicas": 100 * igual.sum() / max(ambos.sum(), 1),
                "dif_mediana_abs": float(np.median(np.abs(a[ambos] - b[ambos])))
                if ambos.any()
                else np.nan,
                "vacias_solo_en_archivo": int((np.isnan(a) & ~np.isnan(b)).sum()),
                "vacias_solo_al_recalcular": int((~np.isnan(a) & np.isnan(b)).sum()),
            }
        )
    t = pd.DataFrame(filas_cmp)
    pd.set_option("display.width", 200)
    print(t.round(6).to_string(index=False))
    t.to_csv(AQUI / f"recalculo_vs_dataset{args.sufijo}.csv", index=False)
    ses.to_csv(AQUI / f"recalculo_sesiones{args.sufijo}.csv", index=False)


if __name__ == "__main__":
    main()
