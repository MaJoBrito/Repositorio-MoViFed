"""Ajuste de temperatura en validación y error de calibración por tramos de confianza."""

import numpy as np
import torch
import torch.nn as nn


def fit_temperature(logits, labels, max_iter=200, lr=0.01):
    """Ajusta un único escalar T > 0 minimizando la NLL sobre (logits, labels).
    Se parametriza como T = softplus(raw) para garantizar T > 0 durante la optimización."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.float32)
    raw_T = torch.nn.Parameter(
        torch.zeros(1)
    )  # Softplus mantiene positiva la temperatura durante el ajuste.
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([raw_T], lr=lr, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        T = nn.functional.softplus(raw_T) + 1e-3
        loss = bce(logits_t / T, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    T = (nn.functional.softplus(raw_T) + 1e-3).item()
    return T


def expected_calibration_error(probs, labels, n_bins=15):
    """Calcula ECE y MCE agrupando confianza max(p, 1−p), no P(Fight).

    Devuelve también el número de muestras, confianza y acierto medio de cada intervalo.
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confidences = np.maximum(probs, 1 - probs)
    predictions = (probs > 0.5).astype(int)
    correct = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_detail = []
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (
            (confidences > lo) & (confidences <= hi)
            if i > 0
            else (confidences >= lo) & (confidences <= hi)
        )
        count = int(in_bin.sum())
        if count == 0:
            bins_detail.append(
                {"rango": [float(lo), float(hi)], "n": 0, "confianza_media": None, "accuracy": None}
            )
            continue
        acc_bin = float(correct[in_bin].mean())
        conf_bin = float(confidences[in_bin].mean())
        gap = abs(acc_bin - conf_bin)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins_detail.append(
            {
                "rango": [float(lo), float(hi)],
                "n": count,
                "confianza_media": conf_bin,
                "accuracy": acc_bin,
            }
        )

    return float(ece), float(mce), bins_detail
