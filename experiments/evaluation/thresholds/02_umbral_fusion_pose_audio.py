"""Selecciona el umbral de la fusión pose/audio en validación y lo aplica al test por personas."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from movifed.paths import ROOT

AQUI = ROOT / "experiments/evaluation/thresholds"
RAIZ = ROOT
from movifed.fusion.fusion_tardia import ajustar_pesos, fusionar  # noqa: E402

PRED = RAIZ / "experiments/evaluation/people" / "salida" / "predicciones_recolectadas.csv"
SALIDA = AQUI / "salida"
CANDIDATOS = np.linspace(0.05, 0.95, 181)


def umbral_optimo_ba(p, y):
    bas = [balanced_accuracy_score(y, (p > u).astype(int)) for u in CANDIDATOS]
    return float(CANDIDATOS[int(np.argmax(bas))])


def metricas(p, y, umbral):
    pred = (p > umbral).astype(int)
    return {
        "ba": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "recall_violencia": recall_score(y, pred),
        "recall_no_violencia": recall_score(y, pred, pos_label=0),
        "auc": roc_auc_score(y, p),
    }


def main():
    pred = pd.read_csv(PRED)
    agrupado, pliegues = [], []
    for alg in ("fedavg", "fedprox", "centralizado"):
        partes = []
        for k in sorted(pred.pliegue.unique()):
            sel = (pred.pliegue == k) & (pred.algoritmo == alg)
            a = pred[sel & (pred.modalidad == "audio")].set_index("clave")
            p = pred[sel & (pred.modalidad == "pose")].set_index("clave")
            if a.empty or p.empty:
                continue
            j = p.join(a[["p"]], rsuffix="_audio", how="inner")
            probs = np.column_stack([j.p, j.p_audio, np.full(len(j), np.nan)])
            y, val = j.y.to_numpy(), (j.split == "val").to_numpy()
            w = np.r_[ajustar_pesos(probs[val][:, :2], y[val]), 0.0]
            pf = fusionar(probs, np.tile([1.0, 1.0, 0.0], (len(j), 1)), "pesos", w)
            tau = umbral_optimo_ba(pf[val], y[val])
            pliegues.append(
                {
                    "algoritmo": alg,
                    "pliegue": k,
                    "peso_video": round(float(w[0]), 3),
                    "peso_audio": round(float(w[1]), 3),
                    "umbral_val": tau,
                }
            )
            partes.append(pd.DataFrame({"p": pf[~val], "y": y[~val], "tau": tau}))
        t = pd.concat(partes)
        for tipo, umbral in (("0.5", 0.5), ("optimo_val", t.tau.to_numpy())):
            agrupado.append(
                {
                    "modalidad": "pose+audio",
                    "algoritmo": alg,
                    "tipo_umbral": tipo,
                    "n": len(t),
                    **metricas(t.p.to_numpy(), t.y.to_numpy(), umbral),
                }
            )
    agrupado, pliegues = pd.DataFrame(agrupado), pd.DataFrame(pliegues)
    SALIDA.mkdir(exist_ok=True)
    agrupado.to_csv(SALIDA / "umbral_fusion_pose_audio.csv", index=False)
    pliegues.to_csv(SALIDA / "umbral_fusion_pose_audio_pliegues.csv", index=False)
    print(agrupado.round(3).to_string(index=False))
    print("\nUmbral elegido en val por pliegue:\n" + pliegues.to_string(index=False))


if __name__ == "__main__":
    main()
