"""Métricas binarias por clase y exportación de matrices de confusión."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

CLASES = ("NonFight/NoRiesgo", "Fight/Riesgo")


def metricas_extendidas(p, y, nombre=""):
    """Métricas por clase para etiquetas binarias y probabilidades de clase 1.

    Descarta probabilidades NaN y decide con p > 0.5. Incluye la matriz de confusión.
    """
    p, y = np.asarray(p), np.asarray(y)
    ok = ~np.isnan(p)
    p, y = p[ok], y[ok]
    pred = (p > 0.5).astype(int)
    dos_clases = len(np.unique(y)) == 2
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "nombre": nombre,
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "ba": float(balanced_accuracy_score(y, pred)) if dos_clases else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, p)) if dos_clases else float("nan"),
        "recall_clase1": float(rec_c[1]),
        "precision_clase1": float(prec_c[1]),
        "recall_clase0": float(rec_c[0]),
        "precision_clase0": float(prec_c[0]),
        "f1_clase0": float(f1_c[0]),
        "f1_clase1": float(f1_c[1]),
        "recall_macro": float(rec_c.mean()),
        "precision_macro": float(prec_c.mean()),
        "f1_macro": float(f1_c.mean()),
        "soporte_clase0": int(sup_c[0]),
        "soporte_clase1": int(sup_c[1]),
        "matriz_confusion": cm.tolist(),  # [[tn, fp], [fn, tp]]
    }


def graficar_matriz_confusion(cm, titulo, ruta_png, normalizar=True):
    cm = np.asarray(cm, dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True) if normalizar else cm
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1 if normalizar else None)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASES, rotation=20, ha="right")
    ax.set_yticklabels(CLASES)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=9)
    for i in range(2):
        for j in range(2):
            texto = f"{int(cm[i, j])}\n({cm_norm[i, j]:.0%})" if normalizar else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                texto,
                ha="center",
                va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(ruta_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def guardar(resultado, carpeta_salida, carpeta_png=None):
    """Guarda las métricas como JSON y su matriz como PNG.

    carpeta_png permite separar las figuras del directorio de métricas.
    """
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    nombre = resultado["nombre"].replace(" ", "_").replace("/", "-").replace("%", "pct")
    (carpeta_salida / f"{nombre}.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    carpeta_png = Path(carpeta_png) if carpeta_png else carpeta_salida.parent / "matrices_confusion"
    graficar_matriz_confusion(
        resultado["matriz_confusion"], resultado["nombre"], carpeta_png / f"{nombre}.png"
    )
    return resultado
