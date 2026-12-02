"""Resume las métricas de la última ronda de las corridas federadas disponibles."""

import json

import pandas as pd

import movifed.federated.federado as F


def main():
    filas = []
    for f in sorted(F.SALIDA.glob("*_R50.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        if c["modalidad"] not in F.MODALIDADES:  # Se omite la modalidad "audio" desactivada
            continue
        ev = [h for h in r["historial"] if "auc_roc" in h]
        if not ev:
            continue
        u = ev[-1]
        filas.append(
            dict(
                modalidad=c["modalidad"],
                K=c["K"],
                alfa=c["alfa"],
                tasa=c["tasa"],
                rep=c["rep"],
                algoritmo=c["algoritmo"]
                + (f" mu={c['mu']:g}" if c["algoritmo"] == "fedprox" else ""),
                hogares=len(r["hogares_participantes"]),
                BA=u["balanced_accuracy"],
                F1=u["f1"],
                AUC=u["auc_roc"],
                minutos=u["segundos"] / 60,
            )
        )
    t = pd.DataFrame(filas)
    t.to_csv(F.SALIDA / "resumen_resultados.csv", index=False)
    pd.set_option("display.width", 200)
    fmt = lambda d: d.round(3).to_string(index=False)

    for mod in [m for m in ["audio_xdv", "fisio", "video"] if m in set(t.modalidad)]:
        d = t[t.modalidad == mod]
        print(f"\n=================== {mod} ===================")
        b1 = d[
            (d.K == 10)
            & (d.tasa == 0)
            & (d.algoritmo.isin(["fedavg", "fedprox mu=0.01", "centralizado"]))
        ]
        print(
            "Bloque 1 -- algoritmo x alfa (K=10, hogares completos)\n"
            + fmt(b1[["algoritmo", "alfa", "BA", "F1", "AUC"]])
        )
        b2 = d[(d.K == 10) & (d.tasa > 0)]
        if len(b2):
            g = (
                b2.groupby(["alfa", "tasa"])
                .agg(
                    reps=("AUC", "size"),
                    hogares=("hogares", "mean"),
                    BA=("BA", "mean"),
                    AUC=("AUC", "mean"),
                    AUC_sd=("AUC", "std"),
                )
                .reset_index()
            )
            print(
                "\nBloque 2 -- modalidades incompletas (FedAvg, media de repeticiones)\n" + fmt(g)
            )
        b3 = d[
            (d.tasa == 0) & (d.algoritmo == "fedavg") & (d.alfa == (1.0 if mod != "fisio" else 1.0))
        ]
        if len(b3):
            print(
                "\nBloque 3 -- escalabilidad (FedAvg, alfa=1)\n"
                + fmt(b3[["K", "BA", "F1", "AUC"]].sort_values("K"))
            )
        smu = d[
            (d.K == 10) & (d.tasa == 0) & (d.alfa == 1.0) & d.algoritmo.str.startswith("fedprox")
        ]
        if len(smu) > 1:
            print(
                "\nSensibilidad a mu (FedProx, alfa=1)\n"
                + fmt(smu[["algoritmo", "BA", "F1", "AUC"]])
            )
    print(f"\n{len(t)} corridas -> {F.SALIDA / 'resumen_resultados.csv'}")


if __name__ == "__main__":
    main()
