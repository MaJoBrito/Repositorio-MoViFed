"""Evalúa por episodio al promediar las probabilidades de las ventanas de cada video.

La fusión fisiológica mantiene el emparejamiento por clase; sus limitaciones se describen en
REPRODUCIBILITY.md.
"""

import json

import numpy as np
import pandas as pd

from experiments.final.normalization.comun_opt import (
    ALGS,
    D62,
    NOMBRE_ALG,
    S29,
    SALIDA,
    con_ic,
    episodios,
    fusionar,
    logits_fisio,
    prob_fisio,
    umbral_optimo_ba,
    valores,
    ventanas_recolectada,
    OF6,
)

SISTEMAS = {
    "video": (1, 0, 0),
    "audio": (0, 1, 0),
    "video + audio": (1, 1, 0),
    "video + audio + fisio 3A": (1, 1, 1),
}


def conteo_fisio():
    tabla, cols, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    tabla = tabla[tabla[etq].notna()]
    e = tabla.groupby(["actor_id", "emotion_code"])[etq].agg(["mean", "size"])
    te = e.loc[e.index.get_level_values(0).isin(S29.M1.ACT_TEST)]
    mixto = lambda d: int(((d["mean"] > 0) & (d["mean"] < 1)).sum())  # noqa: E731
    return {
        "unidad": "sesión actor × emoción",
        "episodios": len(e),
        "episodios_mixtos": mixto(e),
        "episodios_de_una_sola_ventana": int((e["size"] == 1).sum()),
        "episodios_prueba": len(te),
        "episodios_prueba_mixtos": mixto(te),
        "episodios_prueba_con_mayoria_violencia": int((te["mean"] > 0.5).sum()),
        "max_fraccion_violencia_en_un_episodio_de_prueba": float(te["mean"].max()),
        "ventanas_por_episodio_de_prueba": {
            "min": int(te["size"].min()),
            "mediana": float(te["size"].median()),
            "max": int(te["size"].max()),
        },
        "decision": "no se evalúa por episodio: con la mayoría no hay episodios de prueba positivos",
    }


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    cf = conteo_fisio()
    (SALIDA / "episodios_fisio_conteo.json").write_text(
        json.dumps(cf, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    R = ventanas_recolectada()
    val, test, y, g, vid, fn = R["val"], R["test"], R["y"], R["g"], R["video_origen"], R["fn"]
    Xf = R["tabla"][R["cols"]].to_numpy()
    ref = np.load(D62 / "salida" / "fusion_probs.npz")
    vm = pd.read_csv(D62 / "salida" / "fusion_metricas.csv")
    ver, filas = {}, []
    for alg in ALGS:
        pf = prob_fisio(
            logits_fisio(D62 / "salida" / "modelos" / f"3A__{OF6[alg]}.pt", Xf), fn, val, y
        )
        P = np.column_stack([R["video"][alg], R["audio"][alg], pf])
        for nombre, combo in SISTEMAS.items():
            p = fusionar(P, combo, val, y)
            ver[f"{alg} {nombre}: max dif con experiments/final/salida/fusion_probs.npz"] = (
                float(np.abs(p[test] - ref[f"{alg}__{nombre}"]).max())
            )
            sv, yv, gv, nv = episodios(p, y, vid, g, val)
            st, yt, gt, nt = episodios(p, y, vid, g, test)
            tau = umbral_optimo_ba(sv, yv)
            w = vm[(vm.algoritmo == NOMBRE_ALG[alg]) & (vm.sistema == nombre)].iloc[0]
            filas.append(
                {
                    "algoritmo": NOMBRE_ALG[alg],
                    "sistema": nombre,
                    "unidad": "video de origen",
                    "episodios_val": len(sv),
                    "episodios": len(st),
                    "positivos": int(yt.sum()),
                    "prevalencia": float(yt.mean()),
                    "ventanas_por_episodio_mediana": float(np.median(nt)),
                    "grupos_evento": len(set(gt)),
                    "tau_episodio": tau,
                    "BA con 0.5": valores(yt, st, 0.5)["BA"],
                    **con_ic(yt, gt, st, tau),
                    **{
                        f"ventana {k}": w[k]
                        for k in (
                            "tau",
                            "AUC",
                            "BA",
                            "recall violencia",
                            "recall no violencia",
                            "precisión violencia",
                            "precisión no violencia",
                            "F1 violencia",
                        )
                    },
                    "ventana n": int(w.n),
                    "ventana prevalencia": float(w.prevalencia),
                }
            )
            print(
                f"{NOMBRE_ALG[alg]:<12} {nombre:<26} episodios {len(st)}  τ {tau:.3f}  AUC {filas[-1]['AUC']:.3f}  "
                f"BA {filas[-1]['BA']:.3f}   (ventana: AUC {w.AUC:.3f}, BA {w.BA:.3f})",
                flush=True,
            )
    ver["todo_reproduce_62_(<1e-9)"] = all(v < 1e-9 for v in ver.values())
    (SALIDA / "episodios_verificacion.json").write_text(
        json.dumps(ver, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(filas).to_csv(SALIDA / "episodios_metricas.csv", index=False)
    print(json.dumps(cf, indent=1, ensure_ascii=False))
    print(json.dumps(ver, indent=1, ensure_ascii=False))
    if not ver["todo_reproduce_62_(<1e-9)"]:
        raise SystemExit("las probabilidades de ventana no reproducen 62.")


if __name__ == "__main__":
    main()
