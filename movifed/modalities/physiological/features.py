"""Características EDA/PPG por evento y su línea base temporal."""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

POST_WINDOW = 5.0
BASELINE_WINDOW = 3.0
SESSION_WARMUP = 10.0
MIN_SESSION_PHASIC_STD = 2e-4
SESSION_COOLDOWN = 10.0


def load_signals(eda_path, ppg_path):
    """Carga EDA/PPG y estima sus frecuencias a partir de Time_Sec."""
    eda = pd.read_csv(eda_path, comment="#")
    ppg = pd.read_csv(ppg_path, comment="#")
    fs_eda = 1 / np.median(np.diff(eda["Time_Sec"].values))
    fs_ppg = 1 / np.median(np.diff(ppg["Time_Sec"].values))
    return eda, ppg, fs_eda, fs_ppg


def bandpass(sig, fs, low=0.5, high=8.0, order=3):
    """Aplica un filtro Butterworth pasa banda con filtrado bidireccional."""
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)


def detect_session_scr(eda, fs_eda, amplitude_min=0.05):
    """Detecta SCR sobre la señal fásica estandarizada de la sesión."""
    import neurokit2 as nk

    phasic = eda["EDA_Phasic"].values
    t = eda["Time_Sec"].values
    phasic_z = (phasic - np.mean(phasic)) / np.std(phasic)
    _, info = nk.eda_peaks(
        phasic_z, sampling_rate=fs_eda, method="neurokit", amplitude_min=amplitude_min
    )
    peak_idx = np.asarray(info["SCR_Peaks"])
    amps = np.asarray(info["SCR_Amplitude"])
    peak_times = t[peak_idx] if len(peak_idx) else np.array([])
    return peak_times, amps


def detect_session_ppg_peaks(ppg, fs_ppg, channel="PPG_Infrared"):
    """Filtra PPG y detecta picos de pulso con distancia mínima entre latidos."""
    sig = ppg[channel].values
    t = ppg["Time_Sec"].values
    sig_f = bandpass(sig, fs_ppg)
    min_dist = max(1, int(fs_ppg * 60 / 180))
    peaks, _ = find_peaks(sig_f, distance=min_dist, prominence=np.std(sig_f) * 0.5)
    return t[peaks]


def eda_window_features(eda, t0, t1, scr_times, scr_amps):
    """Resume EDA en [t0, t1), utilizando tiempos y amplitudes de SCR precomputados."""
    win = eda[(eda["Time_Sec"] >= t0) & (eda["Time_Sec"] < t1)]
    if len(win) < 3:
        return {
            "eda_scl_mean": np.nan,
            "eda_scl_slope": np.nan,
            "eda_n_scr": np.nan,
            "eda_scr_amp_mean": np.nan,
            "eda_scr_amp_max": np.nan,
            "eda_scr_latency": np.nan,
        }
    t = win["Time_Sec"].values
    tonic = win["EDA_Tonic"].values
    scl_mean = float(np.mean(tonic))
    slope = float(np.polyfit(t - t[0], tonic, 1)[0]) if len(t) > 1 else np.nan
    mask = (scr_times >= t0) & (scr_times < t1)
    n_scr = int(mask.sum())
    if n_scr > 0:
        amp_mean, amp_max = float(np.mean(scr_amps[mask])), float(np.max(scr_amps[mask]))
        latency = float(scr_times[mask][0] - t0)
    else:
        amp_mean, amp_max, latency = 0.0, 0.0, np.nan
    return {
        "eda_scl_mean": scl_mean,
        "eda_scl_slope": slope,
        "eda_n_scr": n_scr,
        "eda_scr_amp_mean": amp_mean,
        "eda_scr_amp_max": amp_max,
        "eda_scr_latency": latency,
    }


def ppg_window_features(t0, t1, peak_times):
    """Obtiene frecuencia cardíaca y RMSSD de los intervalos válidos; RMSSD se expresa en ms."""
    mask = (peak_times >= t0) & (peak_times < t1)
    pt = peak_times[mask]
    if len(pt) < 3:
        return {"ppg_hr_mean": np.nan, "ppg_hr_max": np.nan, "ppg_rmssd": np.nan}
    ibi = np.diff(pt)
    ibi = ibi[(ibi > 0.25) & (ibi < 2.0)]
    if len(ibi) < 2:
        return {"ppg_hr_mean": np.nan, "ppg_hr_max": np.nan, "ppg_rmssd": np.nan}
    hr_series = 60.0 / ibi
    rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000)
    return {
        "ppg_hr_mean": float(np.mean(hr_series)),
        "ppg_hr_max": float(np.max(hr_series)),
        "ppg_rmssd": rmssd,
    }
