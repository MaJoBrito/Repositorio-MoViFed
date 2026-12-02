"""Particiones por archivo mediante Dirichlet y agrupación fisiológica por sujeto.

Audio y video se reparten de forma independiente. Los escenarios de ausencia retiran una
modalidad de los hogares seleccionados.
"""

import random

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/preprocessing/homes"
RAIZ = ROOT
SALIDA = AQUI / "manifiestos"
FISIO_CSV = (
    DATA_ROOT
    / "senales_fisiologicas/modelos_y_features"
    / "SEÑALES_FISIO"
    / "probabilidades_riesgo_oof.csv"
)
AUDIO_DIR = (
    DATA_ROOT / "video/rwf2000_y_sinteticos" / "Data Sintetica Audio" / "Dataser Original Audio"
)

# configuración
K_LISTA = [3, 5, 10]  # K = 10 es la referencia; 3 y 5 se usan para evaluar escalabilidad.
K_BASE = 10
ALFAS = [100.0, 1.0, 0.5]  # ~IID, moderado, no-IID fuerte (0.1 dejaba hogares de una sola clase)
TASAS_INCOMPLETAS = [0.0, 0.2, 0.4, 0.6, 0.8]
N_REPETICIONES = 5
MODALIDADES = ("video", "audio", "fisio")
SEMILLA = 20260926
MIN_FRAC_TAMANO = 0.10  # Un hogar debe tener >= 10 % del tamaño medio (en ventanas)
MAX_INTENTOS = 5000
# Actores reservados para la prueba fisiológica global.
# La lista de prueba contiene solo sujetos presentes en la tabla.
ACTORES_TEST = [7, 11, 16, 18]
# Semillas y fracciones de la partición audiovisual de referencia.
SEED_SPLIT_AUDIO, TRAIN_FRAC, VAL_FRAC = 20260903, 0.70, 0.15
N_VENTANAS_TEST_AUDIO = 5415


# Audio / video: pools
def pool_audio():
    """Reproduce la partición de referencia 70/15/15 por archivo y devuelve (pool, test)."""
    df = pd.read_csv(AQUI / "audio_archivos.csv")
    marcador = "Dataser Original Audio/"  # Rutas guardadas desde Windows: se recorta a relativa
    df["rel"] = df["ruta"].map(lambda r: r.replace("\\", "/").split(marcador)[-1])
    random.seed(SEED_SPLIT_AUDIO)
    pool, test = [], []
    for label, clase in enumerate(["NonFight", "Fight"]):
        sub = df[df.clase == clase].sort_values("rel")
        archivos = list(sub.rel)
        random.shuffle(archivos)
        n = len(archivos)
        n_pool = int(n * TRAIN_FRAC) + int(n * VAL_FRAC)
        en_pool = set(archivos[:n_pool])
        orden = {
            a: i for i, a in enumerate(archivos[:n_pool])
        }  # Se conserva el orden barajado de la partición de referencia.
        p = sub[sub.rel.isin(en_pool)].copy()
        p["orden_clase"] = p.rel.map(orden)
        pool.append(p.sort_values("orden_clase"))
        test.append(sub[~sub.rel.isin(en_pool)])
    pool = pd.concat(pool)[["rel", "label", "n_ventanas"]].rename(columns={"rel": "archivo"})
    test = pd.concat(test)[["rel", "label", "n_ventanas"]].rename(columns={"rel": "archivo"})
    return pool.reset_index(drop=True), test.reset_index(drop=True)


def pool_video():
    df = pd.read_csv(AQUI / "video_archivos.csv")
    es_test = df.conjunto.eq("test")
    cols = ["ruta", "label", "n_ventanas"]
    return (
        df[~es_test][cols].rename(columns={"ruta": "archivo"}).reset_index(drop=True),
        df[es_test][cols].rename(columns={"ruta": "archivo"}).reset_index(drop=True),
    )


# Dirichlet
def dirichlet_por_etiqueta(pool, K, alfa, rng):
    """Para cada clase c: p ~ Dir(alfa * 1_K) y los archivos de esa clase se reparten entre los
    K hogares según p (por archivo). Se reintenta hasta que cada hogar alcance el tamaño mínimo
    (en ventanas); si no se logra en MAX_INTENTOS, se conserva el mejor intento y se marca."""
    minimo = MIN_FRAC_TAMANO * pool.n_ventanas.sum() / K
    mejor, mejor_min, ok = None, -1, False
    for intento in range(1, MAX_INTENTOS + 1):
        hogar = np.empty(len(pool), dtype=int)
        for c in (0, 1):
            idx = np.where(pool.label.values == c)[0]
            idx = rng.permutation(idx)
            p = rng.dirichlet(alfa * np.ones(K))
            cortes = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for h, parte in enumerate(np.split(idx, cortes)):
                hogar[parte] = h
        tam = np.bincount(hogar, weights=pool.n_ventanas.values, minlength=K)
        if tam.min() > mejor_min:
            mejor, mejor_min = hogar.copy(), tam.min()
        if tam.min() >= minimo:
            ok = True
            break
    return mejor, ok, intento


def emd_clases(labels_h, pesos_h, labels_g, pesos_g):
    """EMD (Wasserstein 1-D, distancia unitaria entre clases 0 y 1) entre la distribución de
    clases de un hogar y la global. Con 2 clases equivale a |p_h(Fight) - p_g(Fight)|."""
    if pesos_h.sum() == 0:
        return float("nan")
    return float(wasserstein_distance(labels_h, labels_g, pesos_h, pesos_g))


def estadisticas(pool, hogar, K, etiqueta):
    """Una fila por hogar + EMD respecto a la distribución global del pool."""
    filas = []
    for h in range(K):
        s = pool[hogar == h]
        filas.append(
            {
                "hogar": h,
                "archivos": len(s),
                "ventanas": int(s.n_ventanas.sum()),
                "ventanas_fight": int(s[s.label == 1].n_ventanas.sum()),
            }
        )
    e = pd.DataFrame(filas)
    e["pct_fight"] = e.ventanas_fight / e.ventanas.replace(0, np.nan)
    global_lab = np.array([0, 1])
    global_pes = np.array(
        [pool[pool.label == 0].n_ventanas.sum(), pool[pool.label == 1].n_ventanas.sum()], float
    )
    e["emd"] = [
        emd_clases(
            global_lab,
            np.array([r.ventanas - r.ventanas_fight, r.ventanas_fight], float),
            global_lab,
            global_pes,
        )
        for r in e.itertuples()
    ]
    e.insert(0, "modalidad", etiqueta)
    return e


def hogares_fisio(K):
    """Un hogar por sujeto; se fusionan los dos hogares más pequeños hasta llegar a K."""
    d = pd.read_csv(FISIO_CSV)
    d = d[~d.actor_id.isin(ACTORES_TEST)]
    resumen = d.groupby("actor_id").riesgo_bin_true.agg(filas="size", riesgo="sum")
    grupos = [([a], int(r.filas), int(r.riesgo)) for a, r in resumen.iterrows()]
    while len(grupos) > K:
        grupos.sort(key=lambda g: g[1])
        a, b = grupos[0], grupos[1]
        grupos = [(a[0] + b[0], a[1] + b[1], a[2] + b[2])] + grupos[2:]
    return grupos


def estadisticas_fisio(grupos, etiqueta="fisio"):
    total_f, total_r = sum(g[1] for g in grupos), sum(g[2] for g in grupos)
    filas = []
    for h, (actores, f, r) in enumerate(sorted(grupos, key=lambda g: -g[1])):
        emd = (
            wasserstein_distance([0, 1], [0, 1], [f - r, r], [total_f - total_r, total_r])
            if f
            else float("nan")
        )
        filas.append(
            {
                "modalidad": etiqueta,
                "hogar": h,
                "actores": "+".join(map(str, sorted(actores))),
                "archivos": len(actores),
                "ventanas": f,
                "ventanas_fight": r,
                "pct_fight": r / f,
                "emd": emd,
            }
        )
    return pd.DataFrame(filas)


# Escenarios de modalidades
def escenarios(K, rng):
    """Por tasa y repetición: qué hogares están incompletos y qué modalidad pierde cada uno."""
    filas = []
    for tasa in TASAS_INCOMPLETAS:
        n_inc = K * tasa
        if abs(n_inc - round(n_inc)) > 1e-9:
            continue  # K=3 no puede representar 20 %, etc.
        n_inc = int(round(n_inc))
        for rep in range(N_REPETICIONES if n_inc else 1):
            inc = rng.choice(K, n_inc, replace=False) if n_inc else []
            perdida = {int(h): MODALIDADES[rng.integers(3)] for h in inc}
            for h in range(K):
                filas.append(
                    {
                        "K": K,
                        "tasa_incompletos": tasa,
                        "repeticion": rep,
                        "hogar": h,
                        "modalidad_faltante": perdida.get(h, ""),
                    }
                )
    return pd.DataFrame(filas)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    a_pool, a_test = pool_audio()
    v_pool, v_test = pool_video()
    nv_test = int(a_test.n_ventanas.sum())
    print(
        f"Audio: pool {len(a_pool)} archivos / {a_pool.n_ventanas.sum()} ventanas; "
        f"test {len(a_test)} archivos / {nv_test} ventanas "
        f"({'OK, coincide con el test conocido' if nv_test == N_VENTANAS_TEST_AUDIO else 'ATENCIÓN: no coincide con 5415'})"
    )
    print(
        f"Video: pool {len(v_pool)} archivos / {v_pool.n_ventanas.sum()} ventanas; "
        f"test {len(v_test)} archivos / {v_test.n_ventanas.sum()} ventanas"
    )
    a_test.to_csv(SALIDA / "audio_test_global.csv", index=False)
    v_test.to_csv(SALIDA / "video_test_global.csv", index=False)

    resumen, esc = [], []
    for K in K_LISTA:
        esc.append(escenarios(K, np.random.default_rng(SEMILLA + K)))
        # Fisiológico (no depende de alfa)
        gf = hogares_fisio(K)
        ef = estadisticas_fisio(gf)
        ef.insert(0, "K", K)
        ef.insert(1, "alfa", "sujeto")
        resumen.append(ef)
        filas_manifiesto = [
            (h, a, f, r)
            for h, (acts, f, r) in enumerate(sorted(gf, key=lambda g: -g[1]))
            for a in acts
        ]
        pd.DataFrame(
            filas_manifiesto, columns=["hogar", "actor_id", "filas_hogar", "riesgo_hogar"]
        ).to_csv(SALIDA / f"fisio_K{K}.csv", index=False)
        for alfa in ALFAS:
            for nombre, pool in (("audio", a_pool), ("video", v_pool)):
                rng = np.random.default_rng(
                    SEMILLA + K * 1000 + int(alfa * 100) + (7 if nombre == "video" else 0)
                )
                hogar, ok, intentos = dirichlet_por_etiqueta(pool, K, alfa, rng)
                e = estadisticas(pool, hogar, K, nombre)
                e.insert(0, "K", K)
                e.insert(1, "alfa", alfa)
                e["cumple_minimo"] = ok
                e["intentos"] = intentos
                resumen.append(e)
                out = pool.copy()
                out["hogar"] = hogar
                out.to_csv(SALIDA / f"{nombre}_K{K}_alfa{alfa:g}.csv", index=False)
                print(
                    f"K={K:>2} alfa={alfa:>5g} {nombre:>5}: hogares {int(e.ventanas.min())}-{int(e.ventanas.max())} ventanas, "
                    f"EMD media {e.emd.mean():.3f} máx {e.emd.max():.3f}, mínimo {'OK' if ok else 'NO CUMPLE'} ({intentos} intentos)"
                )
    pd.concat(esc).to_csv(SALIDA / "escenarios_modalidades_faltantes.csv", index=False)
    pd.concat(resumen).to_csv(SALIDA / "resumen_particiones.csv", index=False)

    ef = hogares_fisio(K_BASE)
    print("\nFisiológico K=10 (hogar: actores, filas, riesgo):")
    for h, (acts, f, r) in enumerate(sorted(ef, key=lambda g: -g[1])):
        print(f"  hogar {h}: actores {sorted(acts)}  filas {f}  riesgo {r} ({r / f:.0%})")


if __name__ == "__main__":
    main()
