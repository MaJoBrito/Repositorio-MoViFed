"""Valida por hogares el ajuste federado y la fusión audiovisual."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from movifed.paths import ROOT

AQUI = ROOT / "experiments/multimodal/previous"
import experiments.multimodal.previous.ajuste_federado as AJ  # noqa: E402
import movifed.fusion.fusion as FU  # noqa: E402

SALIDA = AQUI / "validacion_hogares"
N_PLIEGUES = 5
RONDAS = {"audio": 300, "video": 30}
ALGORITMOS = ("fedavg", "centralizado")
ENTRADAS = ("video", "audio", "audio+video")


def pliegues(hogares):
    orden = np.random.default_rng(AJ.SEMILLA).permutation(sorted(hogares))
    return [sorted(int(h) for h in orden[i::N_PLIEGUES]) for i in range(N_PLIEGUES)]


def particion(vf, test_h, excluir):
    """(vf de entrenamiento del pliegue, máscara de test). Los clips compartidos entre hogares de
    test y de entrenamiento se quitan del lado indicado por `excluir`."""
    en_test = vf.hogar.isin(test_h).to_numpy()
    if excluir == "test":
        test = en_test & ~vf.clip_key.isin(set(vf.clip_key[~en_test])).to_numpy()
        return vf[~en_test], test
    compartidos = set(vf.clip_key[en_test])
    return vf[~en_test & ~vf.clip_key.isin(compartidos).to_numpy()], en_test


def entrenar(vf, ventanas, emb, disp, plan, excluir, modalidades):
    for k, test_h in enumerate(plan):
        carpeta = SALIDA / f"pliegue_{k}"
        carpeta.mkdir(parents=True, exist_ok=True)
        AJ.SALIDA = carpeta  # Correr() guarda modelo, logits e historial ahí
        vf_tr, _ = particion(vf, test_h, excluir)
        for modalidad in modalidades:
            for alg in ALGORITMOS:
                if (carpeta / f"{modalidad}_{alg}.json").exists():
                    print(f"[pliegue {k}] {modalidad} {alg} ya existe, se salta")
                    continue
                print(f"\n[pliegue {k}: test = hogares {test_h}]", flush=True)
                AJ.correr(modalidad, alg, RONDAS[modalidad], vf_tr, ventanas, emb, disp)


def probs_calibradas(Lv, La, y, val, test):
    """Calibra video y audio con val; fusiona audio+video con pesos de val. Devuelve {entrada: p_test}."""
    L = np.stack([Lv, La], axis=1)
    T = np.array([FU.fit_temperature(L[val, j], y[val]) for j in range(2)])
    P = FU.sigmoid(L / T)
    P3 = np.column_stack([P, np.full(len(P), np.nan)])  # (video, audio, fisio=ausente)
    pesos = FU.ajustar_pesos(P3[val][:, :2], y[val])
    pesos = np.array([pesos[0], pesos[1], 0.0])
    m = np.tile([1.0, 1.0, 0.0], (test.sum(), 1))
    return (
        {
            "video": P[test, 0],
            "audio": P[test, 1],
            "audio+video": FU.fusionar(P3[test], m, "pesos", pesos),
        },
        {"T_video": T[0], "T_audio": T[1], "peso_video": pesos[0], "peso_audio": pesos[1]},
    )


def evaluar(vf, plan, excluir):
    base = np.load(AQUI / "logits" / "fedavg_a1.npz")
    y = vf.etiqueta.to_numpy()
    agrupado, por_pliegue, params = [], [], []
    for k, test_h in enumerate(plan):
        carpeta = SALIDA / f"pliegue_{k}"
        vf_tr, test = particion(vf, test_h, excluir)
        val = vf.index.isin(vf_tr.index[vf_tr.split == "val"])
        excluidas = (
            int(vf.hogar.isin(test_h).sum() - test.sum())
            if excluir == "test"
            else int((~vf.hogar.isin(test_h)).sum() - len(vf_tr))
        )
        configs = {"sin ajuste": (base["video"], base["audio"])}
        for alg in ALGORITMOS:
            v = (
                carpeta / "descontinuado" / f"video_{alg}_logits.npy"
            )  # Video descontinuado; sin reajuste: el original
            configs[f"ajuste {alg}"] = (
                np.load(v) if v.exists() else base["video"],
                np.load(carpeta / f"audio_{alg}_logits.npy"),
            )
        for config, (lv, la) in configs.items():
            idx = vf.idx_audio.to_numpy()
            probs, prm = probs_calibradas(lv[idx], la[idx], y, val, test)
            params.append(
                {"pliegue": k, "config": config, **{p: round(float(v), 3) for p, v in prm.items()}}
            )
            for entrada, p in probs.items():
                por_pliegue.append(
                    {
                        "pliegue": k,
                        "hogares_test": str(test_h),
                        "config": config,
                        "entrada": entrada,
                        "excluidas_por_fuga": excluidas,
                        **FU.metricas(p, y[test]),
                    }
                )
                agrupado.append(
                    pd.DataFrame(
                        {
                            "pliegue": k,
                            "config": config,
                            "entrada": entrada,
                            "p": p,
                            "y": y[test],
                            "grupo": vf.grupo.to_numpy()[test],
                        }
                    )
                )
    return pd.concat(agrupado), pd.DataFrame(por_pliegue), pd.DataFrame(params)


def main():
    global SALIDA
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--excluir",
        choices=["test", "train"],
        default="test",
        help="de qué lado se quitan los clips compartidos entre hogares de test y de entrenamiento",
    )
    ap.add_argument("--modalidades", nargs="+", default=["audio", "video"])
    ap.add_argument("--salida", default="validacion_hogares")
    args = ap.parse_args()
    SALIDA = AQUI / args.salida
    t0 = time.time()
    SALIDA.mkdir(exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vf = pd.read_csv(AJ.DATOS / "ventanas_fusion.csv")
    ventanas = pd.read_csv(AJ.DATOS / "ventanas_unicas.csv")
    emb = torch.as_tensor(np.load(AJ.DATOS / "audio_embeddings.npy"))
    plan = pliegues(vf.hogar.unique())
    (SALIDA / "pliegues.json").write_text(
        json.dumps({f"pliegue_{k}": h for k, h in enumerate(plan)}, indent=1)
    )
    print("Pliegues (hogares de test):", plan, flush=True)

    entrenar(vf, ventanas, emb, disp, plan, args.excluir, args.modalidades)

    agrupado, por_pliegue, params = evaluar(vf, plan, args.excluir)
    por_pliegue.to_csv(SALIDA / "metricas_por_pliegue.csv", index=False)
    params.to_csv(SALIDA / "temperaturas_y_pesos.csv", index=False)
    agrupado.to_csv(SALIDA / "predicciones_test_agrupadas.csv", index=False)

    rng = np.random.default_rng(AJ.SEMILLA)
    filas = []
    for (config, entrada), g in agrupado.groupby(["config", "entrada"], sort=False):
        m = FU.metricas(g.p.to_numpy(), g.y.to_numpy())
        ic = FU.bootstrap_ic(g.p.to_numpy(), g.y.to_numpy(), g.grupo.to_numpy(), rng)
        pp = por_pliegue[(por_pliegue.config == config) & (por_pliegue.entrada == entrada)]
        filas.append(
            {
                "config": config,
                "entrada": entrada,
                "n": m["n"],
                "positivos": m["positivos"],
                "auc_agrupado": round(m["auc"], 3),
                "auc_ic95": ic["auc_ic95"],
                "ba_agrupado": round(m["ba"], 3),
                "ba_ic95": ic["ba_ic95"],
                "auc_media_pliegues": round(pp.auc.mean(), 3),
                "auc_de_pliegues": round(pp.auc.std(), 3),
            }
        )
    resumen = pd.DataFrame(filas)
    resumen.to_csv(SALIDA / "resumen.csv", index=False)

    pd.set_option("display.width", 220)
    lado = "test" if args.excluir == "test" else "entrenamiento"
    print(
        f"\nVentanas de {lado} excluidas por escenas compartidas (suma de pliegues): "
        f"{por_pliegue.drop_duplicates('pliegue').excluidas_por_fuga.sum()}"
    )
    print("\nTest agrupado (hogares no vistos):")
    print(resumen.to_string(index=False))
    print("\nAUC por pliegue:")
    print(
        por_pliegue.pivot_table(
            index=["pliegue", "hogares_test"], columns=["config", "entrada"], values="auc"
        )
        .round(3)
        .to_string()
    )
    print(f"\nTiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
