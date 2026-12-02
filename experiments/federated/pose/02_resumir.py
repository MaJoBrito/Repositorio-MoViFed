"""Reúne las métricas de PoseTCN y sus referencias comparativas de VideoDSCNN."""

import ast
import json

import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/federated/pose"
RAIZ = ROOT
SALIDA = AQUI / "salida"


def resumen_pose():
    plan = pd.read_csv(SALIDA / "plan_corridas.csv")
    plan["excluidos"] = plan.excluidos.map(ast.literal_eval)
    completa = {(r.alfa, r.algoritmo): r.nombre for r in plan[plan.tipo == "base"].itertuples()}
    filas, historial = [], []
    for c in plan.itertuples():
        usada = (
            c.nombre
            if (c.tipo != "incompletos" or c.excluidos)
            else completa[(c.alfa, c.algoritmo)]
        )
        f_met, f_json = SALIDA / "metricas" / f"{usada}.csv", SALIDA / "corridas" / f"{usada}.json"
        if not f_met.exists():
            continue
        info = json.loads(f_json.read_text(encoding="utf-8"))
        met = pd.read_csv(f_met).drop(columns="corrida")
        met.insert(0, "escenario", c.nombre)
        met.insert(1, "tipo", c.tipo)
        met.insert(2, "alfa", c.alfa)
        met.insert(3, "algoritmo", c.algoritmo)
        met.insert(4, "tasa", c.tasa)
        met.insert(5, "rep", c.rep)
        met.insert(6, "hogares_sin_video", str(c.excluidos))
        met.insert(7, "corrida_usada", usada)
        met.insert(8, "ronda_elegida", info["ronda_elegida"])
        filas.append(met)
        if usada == c.nombre:
            h = pd.DataFrame(info["historial"])
            h.insert(0, "corrida", c.nombre)
            historial.append(h)
    if not filas:
        print("Todavía no hay corridas terminadas.")
        return
    res = pd.concat(filas, ignore_index=True)
    res.to_csv(SALIDA / "resumen_pose.csv", index=False)
    pd.concat(historial, ignore_index=True).to_csv(SALIDA / "historial_pose.csv", index=False)
    print(f"resumen_pose.csv: {res.escenario.nunique()} de {len(plan)} escenarios con resultados")


def historico_videodscnn():
    """Reúne las referencias comparativas de VideoDSCNN sin recalcular predicciones."""
    partes = []
    esc = (
        RAIZ / "experiments/evaluation/metrics" / "salida" / "11_entorno_federado_por_escenario.csv"
    )
    if esc.exists():
        d = pd.read_csv(esc)
        d = d[d.modalidad == "video"].assign(
            experimento="simulacion_117_corridas (6.)",
            origen=str(esc.relative_to(RAIZ)),
            tipo_umbral="0.5",
        )
        partes.append(d)
    rec = (
        RAIZ
        / "experiments/evaluation/metrics"
        / "salida"
        / "12_recalibracion_umbral_client_drift.csv"
    )
    if rec.exists():
        d = pd.read_csv(rec)
        partes.append(
            d[d.modalidad == "video"].assign(
                experimento="recalibracion_client_drift", origen=str(rec.relative_to(RAIZ))
            )
        )
    for nombre, experimento in (
        ("comparacion_caida_intermitente.csv", "caida_intermitente"),
        ("recalibracion_umbral_caida.csv", "caida_intermitente_recalibrada"),
    ):
        f = RAIZ / "experiments/disconnections" / "salida" / nombre
        if f.exists():
            d = pd.read_csv(f)
            partes.append(
                d[d.modalidad == "video"].assign(
                    experimento=experimento, origen=str(f.relative_to(RAIZ))
                )
            )
    pond = RAIZ / "18. Perdida Ponderada Client Drift" / "salida" / "comparacion_pesos.csv"
    if pond.exists():
        partes.append(
            pd.read_csv(pond).assign(
                experimento="perdida_ponderada", origen=str(pond.relative_to(RAIZ))
            )
        )
    if partes:
        h = pd.concat(partes, ignore_index=True)
        h.insert(0, "modelo_video", "VideoDSCNN (histórico)")
        cols = ["modelo_video", "experimento", "origen"] + [
            c for c in h.columns if c not in ("modelo_video", "experimento", "origen")
        ]
        h[cols].to_csv(SALIDA / "historico_videodscnn.csv", index=False)
        print(f"historico_videodscnn.csv: {len(h)} filas de {h.experimento.nunique()} experimentos")


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    resumen_pose()
