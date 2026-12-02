"""Reúne la tabla principal y los contrastes estadísticos con el fisiológico 3A.

Conserva el esquema de tablas usado por los contrastes del capítulo; no requiere ejecutar una
interfaz de dashboard.
"""

import json

import numpy as np
import pandas as pd

from movifed.paths import ROOT
from movifed.evaluation.statistics import ALGS, AQUI, RAIZ, cargar, con_ic, holm22, valores

SALIDA = AQUI / "salida"
DASH = SALIDA / "dashboard"
EXP = cargar("exp22", ROOT / "experiments/statistics/exportar_probabilidades_dashboard.py")
M1 = cargar("v27b", ROOT / "experiments/baseline/physiological_3a/01_variantes_fisio.py")
R12 = cargar("r12b", ROOT / "experiments/evaluation/metrics/12_recalibrar_umbral_client_drift.py")
OF6 = {
    "centralizado": "fisio_K10_a100_t0_r0_centralizado_R50",
    "fedavg": "fisio_K10_a1_t0_r0_fedavg_R50",
    "fedprox": "fisio_K10_a1_t0_r0_fedprox_mu0.01_R50",
}
N22 = {
    "centralizado": "sin federar",
    "fedavg": "federado simple",
    "fedprox": "federado con control",
}
N62 = {"centralizado": "sin federar", "fedavg": "FedAvg", "fedprox": "FedProx"}
CAIDA = "fisio_K10_a1_pcaer0.1_pvolver0.3_fedavg_R50_s20260926"


def probs(n):
    z = np.load(SALIDA / "probs" / f"3A__{n}.npz")
    return z["probs"].astype(float), z["labels"].astype(int)


def pruebas_capitulo():
    d22 = pd.read_csv(RAIZ / "experiments/statistics" / "salida" / "tests_dashboard_completo.csv")
    p62 = pd.read_csv(SALIDA / "pruebas.csv")
    mapa = {}
    for a, b in (("centralizado", "fedavg"), ("centralizado", "fedprox"), ("fedavg", "fedprox")):
        mapa[("1. Modelo global · Fisiológico", f"fisiológico: {N22[b]} vs {N22[a]}")] = (
            "1. Modelo global · Fisiológico 3A",
            f"fisiológico 3A: {N62[b]} vs {N62[a]}",
        )
    for alg in ALGS:
        mapa[
            (
                "2. Umbral calibrado (modelos oficiales)",
                f"fisiológico, {N22[alg]}: calibrado vs 0.5",
            )
        ] = (
            "2. Umbral calibrado (fisiológico 3A)",
            f"fisiológico 3A, {N62[alg]}: calibrado vs 0.5",
        )
    for alg in ("fedavg", "fedprox"):
        mapa[("5. Client drift (umbral calibrado vs 0.5)", f"fisiológico, {N22[alg]}, α = 1")] = (
            "2. Umbral calibrado (fisiológico 3A)",
            f"fisiológico 3A, {N62[alg]}: calibrado vs 0.5",
        )
        mapa[("3. Global vs locales", f"fisiológico, {N22[alg]}: global vs locales")] = (
            "3. Global vs locales (fisiológico 3A)",
            f"fisiológico 3A, {N62[alg]}: global vs locales",
        )
    for t in (20, 40, 60, 80):
        mapa[
            ("6. Hogares incompletos (vs 0 %)", f"fisiológico, α = 1: {t}% sin la modalidad vs 0 %")
        ] = (
            "6. Hogares incompletos (vs 0 %) · fisiológico 3A",
            f"fisiológico 3A: {t}% sin la modalidad vs 0 %",
        )
    mapa[("7. Caída intermitente (con vs sin caídas)", "fisiológico, α = 1")] = (
        "7. Caída intermitente (con vs sin caídas) · fisiológico 3A",
        "fisiológico 3A",
    )
    out, sustituidas = d22.copy(), 0
    out["fuente_fila"] = "22. (sin cambios)"
    cols = ["A", "B", "diferencia", "ic95_inf", "ic95_sup", "p_valor", "n_grupos"]
    for i, r in d22.iterrows():
        k = (r.familia, r.comparacion)
        if k in mapa:
            f62, c62 = mapa[k]
            x = p62[(p62.familia == f62) & (p62.comparacion == c62) & (p62.metrica == r.metrica)]
            assert len(x) == 1, (k, r.metrica)
            for c in cols:
                out.loc[i, c] = x.iloc[0][c]
            out.loc[i, "n_ventanas"] = x.iloc[0].get("n_ventanas", np.nan)
            out.loc[i, "fuente_fila"] = "experiments/final/salida/pruebas.csv (3A)"
            sustituidas += 1
    assert (
        not out.comparacion.str.contains("fisiol").any()
        or (out[out.comparacion.str.contains("fisiol")].fuente_fila != "22. (sin cambios)").all()
    )
    out["p_holm_capitulo"] = d22.p_holm
    out["p_holm"] = np.nan
    for _, i in out.groupby("familia").groups.items():
        out.loc[i, "p_holm"] = holm22(out.loc[i, "p_valor"].to_numpy())
    out["significativa"] = np.where(out.p_holm < 0.05, "sí", "no")
    out["significativa_capitulo"] = d22.significativa
    # Comprobación: las filas que no se sustituyen y cuya familia no tiene fisiológico conservan su p de Holm
    fam_fis = set(out[out.fuente_fila != "22. (sin cambios)"].familia)
    sin = out[~out.familia.isin(fam_fis)]
    assert np.allclose(
        sin.p_holm, sin.p_holm_capitulo, atol=5e-4, equal_nan=True
    )  # Las tablas de referencia guardan p redondeadas a cinco decimales.
    out.to_csv(SALIDA / "pruebas_capitulo.csv", index=False)
    return out, sustituidas


def tabla_principal():
    filas = []
    au = dict(
        np.load(
            RAIZ
            / "experiments/statistics"
            / "salida"
            / "probabilidades_dashboard"
            / "audio_oficiales.npz"
        )
    )
    # Evaluación de PoseTCN sobre el test público, sin sobrescribir las tablas de referencia.
    import torch

    X = torch.as_tensor(np.load(EXP.E.LOCAL / "caracteristicas.npy").astype(np.float32))
    idx = pd.read_csv(EXP.E.SALIDA / "caracteristicas_indice.csv", keep_default_na=False)
    fila = {(f, c): i for i, (f, c) in enumerate(zip(idx.fuente, idx.clave))}
    man_v = EXP.MA.cargar_manifiesto("video")
    ev_v = man_v[man_v.split.isin(["val", "test"])].reset_index(drop=True)
    ev_v["fila"] = [fila[(f, c)] for f, c in zip(ev_v.fuente, ev_v.clave)]
    y_v = ev_v.etiqueta.to_numpy().astype(int)
    t_prev = ((ev_v.split == "test") & (ev_v.fuente == "previa")).to_numpy()
    vid = {}
    for alg, stem in EXP.POSE.items():
        L = EXP.P5.logits_pose(stem, X, torch.device("cpu"))[ev_v.fila.to_numpy()]
        vid.update(
            EXP.calibrar(L, ev_v, y_v, alg, f"pose_oficial_{alg}")
        )  # Se contrasta con las métricas unimodales de referencia.
    g_v = ev_v.unidad.to_numpy()[t_prev].astype(str)
    for alg in ALGS:
        for mod, y, g, p, u in (
            (
                "Audio (YAMNet)",
                au["y_previa"],
                au["grupo_previa"],
                au[f"{alg}_previa_p"],
                float(au[f"{alg}_previa_umbral"]),
            ),
            (
                "Video (PoseTCN)",
                y_v[t_prev],
                g_v,
                vid[f"{alg}_previa_p"],
                float(vid[f"{alg}_previa_umbral"]),
            ),
        ):
            filas.append(
                {
                    "modalidad": mod,
                    "algoritmo": N62[alg],
                    "prueba": "test de datasets públicos (experiments/evaluation/metrics/10_)",
                    "unidad": "ventanas",
                    "umbral": u,
                    "n": len(y),
                    "positivos": int(y.sum()),
                    "prevalencia": float(np.mean(y)),
                    "grupos_bootstrap": "video",
                    **con_ic(np.asarray(y).astype(int), g, np.asarray(p, float), u),
                    "cambia": "no",
                }
            )
    m62 = pd.read_csv(SALIDA / "metricas.csv")
    for alg in ALGS:
        r = (
            m62[(m62.modelo == "fisiológico 3A (62.)") & (m62.algoritmo == N62[alg])]
            .iloc[0]
            .to_dict()
        )
        r.pop("modelo")
        r.pop("algoritmo")
        filas.append(
            {
                "modalidad": "Fisiológico 3A",
                "algoritmo": N62[alg],
                "prueba": "mitad del test de actores 7, 11, 16, 18 (semilla 777)",
                "unidad": "frases",
                "grupos_bootstrap": "actor×emoción",
                **r,
                "cambia": "sí",
            }
        )
    fm = pd.read_csv(SALIDA / "fusion_metricas.csv")
    for alg in ALGS:
        r = (
            fm[(fm.algoritmo == N62[alg]) & (fm.sistema == "video + audio + fisio 3A")]
            .iloc[0]
            .to_dict()
        )
        filas.append(
            {
                "modalidad": "Fusión video + audio + fisio 3A",
                "algoritmo": N62[alg],
                "prueba": "test recolectado de 6 personas nuevas (experiments/baseline/maestro/11.)",
                "unidad": "ventanas",
                "umbral": r["tau"],
                "grupos_bootstrap": "evento",
                **{
                    k: v
                    for k, v in r.items()
                    if k not in ("algoritmo", "sistema", "tau", "video", "audio", "pesos")
                },
                "cambia": "sí",
            }
        )
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "tabla_principal.csv", index=False)
    return t


def fila_ext(p, y, u, **extra):
    return M1.fila(p, y, u, **extra)


def dashboard(loc62, corr, hist):
    DASH.mkdir(parents=True, exist_ok=True)
    nota = []
    # Fisiología: 0.5 y umbral elegido en la mitad de selección del test.
    f = []
    for alg in ALGS:
        p, y = probs(OF6[alg])
        iv, it = R12.dividir_val_test(len(p))
        u, ad = R12.elegir_umbral(p[iv], y[iv])
        base = dict(
            modalidad="fisio",
            algoritmo=alg,
            corrida=f"3A__{OF6[alg]}",
            metodo_umbral="mitad del test (semilla 777)",
        )
        r05 = fila_ext(p[it], y[it], 0.5, tipo_umbral="0.5", **base)
        r05.pop("umbral")
        f.append(
            {
                "tipo_umbral": "0.5",
                **base,
                "umbral": 0.5,
                **{k: v for k, v in r05.items() if k not in base and k != "tipo_umbral"},
            }
        )
        rc = fila_ext(p[it], y[it], u, tipo_umbral="calibrado", **base)
        rc.pop("umbral")
        f.append(
            {
                "tipo_umbral": "calibrado",
                **base,
                "umbral": u,
                **{k: v for k, v in rc.items() if k not in base and k != "tipo_umbral"},
                "se_adopta": ad,
            }
        )
    pd.DataFrame(f).to_csv(DASH / "fisio_oficial_umbral.csv", index=False)
    # Fisiología 3A sobre ventanas recolectadas, emparejada por clase.
    fm = pd.read_csv(SALIDA / "fusion_metricas.csv")
    fp = pd.read_csv(SALIDA / "fusion_parametros.csv")
    z = np.load(SALIDA / "fusion_probs.npz")
    ft = []
    for alg in ALGS:
        p = z[f"{alg}__fisiológico 3A"]
        y = z["y"]
        r = fm[(fm.algoritmo == N62[alg]) & (fm.sistema == "fisiológico 3A")].iloc[0]
        T = float(
            fp[
                (fp.algoritmo == N62[alg]) & (fp.parametro == "fisio 3A propio temperatura")
            ].valor.iloc[0]
        )
        for tipo, u in (("0.5", 0.5), ("calibrado", float(r.tau))):
            e = fila_ext(p, y, u)
            ft.append(
                {
                    "tipo_umbral": tipo,
                    "modalidad": "fisio",
                    "algoritmo": alg,
                    "fuente": "recolectada (maestro, emparejado por clase con la etiqueta A; experiments/final/02_)",
                    "temperatura": T,
                    "metodo_umbral": "val del maestro",
                    **e,
                }
            )
    pd.DataFrame(ft).to_csv(DASH / "fisio_maestro_umbral.csv", index=False)
    # Modelos globales y locales: K10, FedAvg/FedProx y selección en una mitad del test.
    m = {
        "AUC": "auc",
        "BA": "ba",
        "F1 violencia": "f1",
        "recall violencia": "recall_clase1",
        "recall no violencia": "recall_clase0",
        "precisión violencia": "precision_clase1",
        "precisión no violencia": "precision_clase0",
        "accuracy": "accuracy",
    }
    lo = loc62.rename(columns=m).assign(
        tipo_umbral="calibrado",
        modalidad="fisio",
        pliegue=0,
        dispositivo="cpu",
        test="unico",
        metodo_umbral="mitad del test (semilla 777)",
    )
    lo.to_csv(DASH / "fisio_locales_umbral.csv", index=False)
    # Se extrae únicamente el historial de pérdida de cada corrida.
    for n in (OF6["fedavg"], OF6["centralizado"]):
        h = hist[hist.corrida == n][["ronda", "perdida_local_media", "auc_test"]].rename(
            columns={"auc_test": "auc_roc"}
        )
        (DASH / f"{n}.json").write_text(
            json.dumps(
                {
                    "historial": h.to_dict("records"),
                    "fuente": "experiments/final/salida/historial.csv (3A)",
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    # Se sustituyen las filas fisiológicas de las tablas por escenario.
    esc = pd.read_csv(
        RAIZ / "experiments/evaluation/metrics" / "salida" / "11_entorno_federado_por_escenario.csv"
    )
    emd = {}
    S29 = cargar("sim29b", ROOT / "experiments/federated/physiological/01_simulacion_fisio.py")
    t3, _, etq = S29.tablas()["3A_sin_4_de_la_etiqueta"]
    for K in (3, 5, 10):
        man = pd.read_csv(S29.D.MANIFIESTOS / f"fisio_K{K}.csv")
        tr = t3[t3.actor_id.isin(man.actor_id)]
        for nombre, col in (("A", etq), ("orig", "y_orig")):
            pg = tr[col].mean()
            e = [
                abs(t3[t3.actor_id.isin(g.actor_id)][col].mean() - pg)
                for _, g in man.groupby("hogar")
            ]
            emd[(K, nombre)] = (float(np.nanmean(e)), float(np.nanmax(e)))
    o = esc[(esc.modalidad == "fisio") & (esc.K == 10) & esc.EMD_medio.notna()].iloc[0]
    nota.append(
        f"EMD fisio K10 con la etiqueta original recalculado = {emd[(10, 'orig')][0]:.4f}/{emd[(10, 'orig')][1]:.4f} "
        f"(referencia por escenario: {o.EMD_medio:.4f}/{o.EMD_max:.4f})"
    )
    ok_emd = (
        abs(emd[(10, "orig")][0] - o.EMD_medio) < 1e-3
        and abs(emd[(10, "orig")][1] - o.EMD_max) < 1e-3
    )
    nuevas = []
    for r in esc[esc.modalidad == "fisio"].itertuples(index=False):
        p, y = probs(r.corrida)
        e = fila_ext(p, y, 0.5)
        c = corr[corr.corrida == r.corrida].iloc[0]
        h = hist[hist.corrida == r.corrida]
        d = r._asdict()
        d.update(
            {
                "hogares": int(c.hogares_que_entrenan),
                "final_accuracy": float(e["accuracy"])
                if "accuracy" in e
                else float(((p > 0.5) == y).mean()),
                "BA": e["ba"],
                "F1": e["f1"],
                "AUC": e["auc"],
                "perdida_local_final": float(h.perdida_local_media.iloc[-1]),
                **{k: v for k, v in e.items() if k in d},
                "EMD_medio": np.nan if pd.isna(r.EMD_medio) else emd[(r.K, "A")][0],
                "EMD_max": np.nan if pd.isna(r.EMD_max) else emd[(r.K, "A")][1],
            }
        )
        nuevas.append(d)
    esc2 = pd.concat([esc[esc.modalidad != "fisio"], pd.DataFrame(nuevas)], ignore_index=True)[
        esc.columns
    ]
    esc2.to_csv(DASH / "11_entorno_federado_por_escenario.csv", index=False)
    # Desconexiones: comparación con 0.5 en test completo y recalibración con test dividido.
    cd = pd.read_csv(
        RAIZ / "experiments/disconnections" / "salida" / "comparacion_caida_intermitente.csv"
    )
    rc = pd.read_csv(
        RAIZ / "experiments/disconnections" / "salida" / "recalibracion_umbral_caida.csv"
    )
    pb, y = probs(OF6["fedavg"])
    pc, _ = probs(CAIDA)
    eb, ec = fila_ext(pb, y, 0.5), fila_ext(pc, y, 0.5)
    i = cd.index[cd.modalidad == "fisio"][0]
    cc = corr[corr.corrida == CAIDA].iloc[0]
    for k, v in {
        "frac_rondas_caido_media": cc.fraccion_media_rondas_caido,
        "rondas_sin_ningun_participante": cc.rondas_sin_participantes,
        "ba_base": eb["ba"],
        "ba_caida": ec["ba"],
        "auc_base": eb["auc"],
        "auc_caida": ec["auc"],
        "recall1_base": eb["recall_clase1"],
        "recall1_caida": ec["recall_clase1"],
        "recall0_base": eb["recall_clase0"],
        "recall0_caida": ec["recall_clase0"],
        "archivo_caida": f"experiments/final/salida/probs/3A__{CAIDA}.npz",
        "archivo_base": f"experiments/final/salida/probs/3A__{OF6['fedavg']}.npz",
    }.items():
        cd.loc[i, k] = v
    for a in ("ba", "auc", "recall1", "recall0"):
        cd.loc[i, f"delta_{a}"] = cd.loc[i, f"{a}_caida"] - cd.loc[i, f"{a}_base"]
    cd.to_csv(DASH / "comparacion_caida_intermitente.csv", index=False)
    iv, it = R12.dividir_val_test(len(pc))
    uc, ad = R12.elegir_umbral(pc[iv], y[iv])
    j = rc.index[rc.modalidad == "fisio"][0]
    vb05, vc05, vcu = (
        valores(y[it], pb[it], 0.5),
        valores(y[it], pc[it], 0.5),
        valores(y[it], pc[it], uc),
    )
    ub = R12.elegir_umbral(pb[iv], y[iv])[0]
    vbu = valores(y[it], pb[it], ub)
    for k, v in {
        "n_val": len(iv),
        "n_test": len(it),
        "umbral_elegido_en_val": uc,
        "se_adopta": ad,
        "base_test_ba_0.5": vb05["BA"],
        "base_test_recall1_0.5": vb05["recall violencia"],
        "caida_test_ba_0.5": vc05["BA"],
        "caida_test_recall1_0.5": vc05["recall violencia"],
        "caida_test_ba_con_umbral": vcu["BA"],
        "caida_test_recall1_con_umbral": vcu["recall violencia"],
        "recupera_recall_de_base": bool(vcu["recall violencia"] >= vbu["recall violencia"]),
    }.items():
        rc.loc[j, k] = v
    rc.to_csv(DASH / "recalibracion_umbral_caida.csv", index=False)
    # Se actualizan con 3A las filas de la fusión de tres modalidades.
    ft11 = pd.read_csv(
        RAIZ / "experiments/baseline/pose" / "salida" / "resultados_fedprox" / "metricas_test.csv"
    )
    cf = pd.read_csv(SALIDA / "fusion_configuraciones.csv")
    cf3 = cf[cf.fisiologico == "3A"].set_index("video")
    for i in ft11.index[(ft11.entrada == "video+audio+fisio") & (ft11.test == "recolectada")]:
        r = cf3.loc[ft11.loc[i, "modelo"]]
        ft11.loc[i, ["auc", "ba", "pesos"]] = [r.AUC, r["BA con 0.5"], r.pesos]
        for c in ("f1", "ece", "brier", "auc_ic95", "ba_ic95"):
            if c in ft11.columns:
                ft11.loc[i, c] = np.nan
    ft11.to_csv(DASH / "metricas_test.csv", index=False)
    # Se actualiza la entrada fisiológica del perfilado y de los mensajes.
    E7 = RAIZ / "experiments/resource_profiling/device" / "resultados"
    perf = json.loads((E7 / "perfilado_modelos.json").read_text(encoding="utf-8"))
    p22 = pd.read_csv(
        RAIZ / "experiments/federated/physiological" / "salida" / "perfilado_22" / "resumen.csv"
    )
    lat = float(
        p22[(p22.modelo == "3A_7_entradas") & (p22.medida == "1hilo_rendimiento")].mediana_ms.iloc[
            0
        ]
    )
    lat95 = float(
        p22[(p22.modelo == "3A_7_entradas") & (p22.medida == "1hilo_rendimiento")].p95_ms.iloc[0]
    )
    ram = float(
        np.median(
            json.loads(
                p22[
                    (p22.modelo == "3A_7_entradas") & (p22.medida == "ram_MB_modelo_e_inferencia")
                ].valores.iloc[0]
            )
        )
    )
    tam = (SALIDA / "modelos" / f"3A__{OF6['fedavg']}.pt").stat().st_size
    for x in perf:
        if x["modelo"] == "fisio":
            x.update(
                {
                    "descripcion": "Regresión logística (fisiológico 3A, 7 entradas, federado; 62.)",
                    "entrada": [1, 7],
                    "parametros": 8,
                    "tamano_MB": tam / 1e6,
                    "latencia_ms_1hilo_mediana": lat,
                    "latencia_ms_1hilo_p95": lat95,
                    "ram_MB_modelo_e_inferencia": ram,
                    "fuente": "experiments/federated/physiological/salida/perfilado_22/resumen.csv (protocolo de 22./2.) y experiments/final/salida/modelos",
                }
            )
    (DASH / "perfilado_modelos.json").write_text(
        json.dumps(perf, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    com29 = next(
        c
        for c in json.loads(
            (
                RAIZ / "experiments/federated/physiological" / "salida" / "comunicacion.json"
            ).read_text(encoding="utf-8")
        )
        if c["variante"].startswith("3A")
    )
    msgs = json.loads((E7 / "registro_mensajes.json").read_text(encoding="utf-8"))
    for x in msgs:
        if x["modalidad"] == "fisio":
            n = x["ventanas_del_hogar"]
            x.update(
                {
                    "contenido_del_mensaje": {
                        **x["contenido_del_mensaje"],
                        "parametros": com29["tensores_enviados"],
                    },
                    "bytes_pesos_serializados": com29["bytes_pesos_serializados"],
                    "bytes_mensaje_FitRes_protobuf": com29["bytes_mensaje_FitRes_protobuf"],
                    "cabecera_bytes": com29["cabecera_bytes"],
                    "bytes_datos_crudos_del_hogar": n * 7 * 4,
                    "chequeos": com29["chequeos"],
                    "verificado": com29["verificado"],
                    "fuente": "experiments/federated/physiological/salida/comunicacion.json (3A, mismos tensores); crudos = frases del hogar × 7 × 4 B",
                }
            )
    (DASH / "registro_mensajes.json").write_text(
        json.dumps(msgs, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    rcom = pd.read_csv(E7 / "resumen_comunicacion.csv")
    k = rcom.index[rcom.modalidad == "fisio"][0]
    kb = com29["bytes_mensaje_FitRes_protobuf"] / 1000
    n_train = int(len(t3[~t3.actor_id.isin([7, 11, 16, 18])]))
    rcom.loc[
        k,
        [
            "KB_por_actualizacion",
            "MB_por_ronda_K10",
            "MB_por_corrida_K10",
            "MB_datos_crudos_K10",
            "inferencia_ms_por_ventana_CPU_1hilo",
        ],
    ] = [kb, kb * 2 * 10 / 1000, kb * 2 * 10 * 50 / 1000, n_train * 7 * 4 / 1e6, lat]
    rcom.loc[k, "reduccion_vs_centralizar"] = (
        rcom.loc[k, "MB_datos_crudos_K10"] / rcom.loc[k, "MB_por_corrida_K10"]
    )
    rcom.to_csv(DASH / "resumen_comunicacion.csv", index=False)
    return {
        "emd_original_reproduce_13": bool(ok_emd),
        "notas": nota,
        "tamano_pt_fedavg_B": tam,
        "latencia_ms": lat,
        "ram_MB": ram,
        "frases_entrenamiento": n_train,
    }


def main():
    pc, n = pruebas_capitulo()
    print(f"pruebas del capítulo: {n} filas sustituidas")
    tp = tabla_principal()
    loc = pd.read_csv(SALIDA / "locales.csv")
    info = dashboard(
        loc, pd.read_csv(SALIDA / "corridas.csv"), pd.read_csv(SALIDA / "historial.csv")
    )
    (SALIDA / "verificaciones_04.json").write_text(
        json.dumps({"filas_sustituidas_en_pruebas": n, **info}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    print(
        tp[
            [
                "modalidad",
                "algoritmo",
                "n",
                "prevalencia",
                "umbral",
                "AUC",
                "BA",
                "recall violencia",
                "precisión violencia",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    x = pc[pc.fuente_fila != "22. (sin cambios)"]
    print(
        x[
            [
                "familia",
                "comparacion",
                "metrica",
                "diferencia",
                "p_holm",
                "significativa",
                "significativa_capitulo",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    cambios = pc[pc.significativa != pc.significativa_capitulo]
    print(
        "Cambios de significancia frente al capítulo:\n",
        cambios[["familia", "comparacion", "metrica", "p_holm_capitulo", "p_holm"]]
        .round(4)
        .to_string(index=False),
    )


if __name__ == "__main__":
    main()
