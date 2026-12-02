"""Construye particiones del video previo agrupadas por fuente y posibles duplicados visuales."""

import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd

from movifed.paths import ROOT

AQUI = ROOT / "experiments/preprocessing/video_groups"
RAIZ = ROOT
SALIDA = AQUI / "salida"
SEMILLA = 20260926
UMBRAL_VISUAL = 6.0
INTENTOS = 20000
SPLITS = ("train", "val", "test")
K, ALFAS = 10, (100.0, 1.0, 0.5)

_spec = importlib.util.spec_from_file_location(
    "PF", ROOT / "movifed/simulation/particiones_federadas.py"
)
PF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PF)


def grupos_fuente(meta, pares):
    padre = list(range(len(meta)))

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    def unir(a, b):
        ra, rb = raiz(a), raiz(b)
        if ra != rb:
            padre[max(ra, rb)] = min(ra, rb)

    prefijo = {}
    for i, (arch, origen) in enumerate(zip(meta.archivo, meta.origen)):
        if origen == "propio":
            p = arch.rsplit(".", 1)[0].rsplit("_", 1)[0]
            if p in prefijo:
                unir(i, prefijo[p])
            else:
                prefijo[p] = i
    enlaces = pares[pares.mediana_hamming <= UMBRAL_VISUAL]
    for i, j in zip(enlaces.i, enlaces.j):
        unir(int(i), int(j))
    r = [raiz(i) for i in range(len(meta))]
    ids = {x: k for k, x in enumerate(sorted(set(r)))}
    return np.array([ids[x] for x in r]), len(enlaces)


def asignar(por_grupo, objetivo, rng):
    total, frac_v = por_grupo.n.sum(), por_grupo.v.sum() / por_grupo.n.sum()
    grupos, n_g, v_g = por_grupo.index.to_numpy(), por_grupo.n.to_numpy(), por_grupo.v.to_numpy()
    mejor, mejor_error = None, np.inf
    for _ in range(INTENTOS):
        asign = np.empty(len(grupos), dtype=int)
        n, v = np.zeros(3), np.zeros(3)
        obj = np.array([objetivo[s] for s in SPLITS])
        for k in rng.permutation(len(grupos)):
            s = int(np.argmax((obj - n) / obj))
            asign[k] = s
            n[s] += n_g[k]
            v[s] += v_g[k]
        if n.min() == 0:
            continue
        error = np.abs(n - obj).sum() / total + np.abs(v / n - frac_v).sum()
        if error < mejor_error:
            mejor, mejor_error = asign.copy(), error
    return {g: SPLITS[s] for g, s in zip(grupos, mejor)}, float(mejor_error)


def main():
    rng = np.random.default_rng(SEMILLA)
    meta = pd.read_csv(SALIDA / "videos_previos_meta.csv")
    pares = pd.read_csv(SALIDA / "pares_casi_duplicados.csv")
    man10 = pd.read_csv(
        RAIZ / "experiments/baseline/maestro" / "salida" / "manifiesto_video.csv",
        keep_default_na=False,
    )
    prev = man10[man10.fuente == "previa"].copy()

    meta["grupo_fuente"], n_enlaces = grupos_fuente(meta, pares)
    grupo_de = dict(zip(meta.ruta, meta.grupo_fuente))
    prev["grupo_fuente"] = prev.ruta_previa.map(grupo_de)
    assert prev.grupo_fuente.notna().all(), "ventana previa sin grupo"
    # Ventanas únicas del maestro (train tiene una fila por ventana; val/test también)
    unicas = prev.drop_duplicates("clave")
    por_grupo = unicas.groupby("grupo_fuente").agg(n=("etiqueta", "size"), v=("etiqueta", "sum"))
    objetivo = {s: int((unicas.split == s).sum()) for s in SPLITS}
    asign, error = asignar(por_grupo, objetivo, rng)

    video = unicas.drop(columns=["hogar"]).copy()
    video["split"] = video.grupo_fuente.map(asign)
    meta["split"] = meta.grupo_fuente.map(asign)

    # Hogares por α, con el pool de entrenamiento agrupado por archivo.
    arch = (
        video[video.split == "train"]
        .groupby("ruta_previa")
        .agg(
            label=("etiqueta", "first"),
            n_ventanas=("etiqueta", "size"),
            grupo_fuente=("grupo_fuente", "first"),
        )
        .reset_index()
        .rename(columns={"ruta_previa": "archivo"})
    )
    (SALIDA / "manifiestos").mkdir(exist_ok=True)
    particiones, resumen_h = {}, []
    for alfa in ALFAS:
        rng_a = np.random.default_rng(
            PF.SEMILLA + K * 1000 + int(alfa * 100) + 7
        )  # Se conserva la fórmula de tamaños mínimos del particionado de video.
        hogar, ok, intentos = PF.dirichlet_por_etiqueta(arch, K, alfa, rng_a)
        p = arch.copy()
        p["hogar"] = hogar
        particiones[alfa] = p
        e = PF.estadisticas(arch, hogar, K, "video")
        e.insert(0, "K", K)
        e.insert(1, "alfa", alfa)
        e["cumple_minimo"] = ok
        e["intentos"] = intentos
        resumen_h.append(e)
    hogar_a1 = dict(zip(particiones[1.0].archivo, particiones[1.0].hogar))
    video["hogar"] = [
        str(int(hogar_a1[r])) if s == "train" else ""
        for r, s in zip(video.ruta_previa, video.split)
    ]
    video = video[
        [
            "fuente",
            "split",
            "hogar",
            "clave",
            "ruta_previa",
            "inicio_previa",
            "etiqueta",
            "unidad",
            "idx_audio",
            "grupo_fuente",
        ]
    ].reset_index(drop=True)
    test_global = (
        video[video.split == "test"]
        .groupby("ruta_previa")
        .agg(
            label=("etiqueta", "first"),
            n_ventanas=("etiqueta", "size"),
            grupo_fuente=("grupo_fuente", "first"),
        )
        .reset_index()
        .rename(columns={"ruta_previa": "archivo"})
    )

    origen_de = dict(zip(meta.ruta, meta.origen))
    idx11 = pd.read_csv(
        RAIZ / "experiments/baseline/pose" / "salida" / "caracteristicas_indice.csv",
        keep_default_na=False,
    )
    claves11 = set(idx11[idx11.fuente == "previa"].clave)
    prefijo = [
        a.rsplit(".", 1)[0].rsplit("_", 1)[0] if origen_de[r] == "propio" else None
        for a, r in zip(video.ruta_previa.map(lambda r: r.rsplit("/", 1)[-1]), video.ruta_previa)
    ]
    video_pref = video.assign(prefijo=prefijo)
    chequeos = {
        "grupo de fuente en un solo split": bool(
            video.groupby("grupo_fuente").split.nunique().max() == 1
        ),
        "prefijo (ID YouTube) del dataset propio en un solo split": bool(
            video_pref.dropna(subset=["prefijo"]).groupby("prefijo").split.nunique().max() == 1
        ),
        "archivo en un solo split": bool(video.groupby("ruta_previa").split.nunique().max() == 1),
        "pares casi duplicados (<= umbral) en el mismo split": bool(
            all(
                meta.split[i] == meta.split[j]
                for i, j in zip(
                    pares[pares.mediana_hamming <= UMBRAL_VISUAL].i,
                    pares[pares.mediana_hamming <= UMBRAL_VISUAL].j,
                )
            )
        ),
        "sin datos recolectados": bool((video.fuente == "previa").all()),
        "mismas ventanas que la parte previa del maestro": set(video.clave) == set(unicas.clave)
        and len(video) == len(unicas),
        "todas las ventanas tienen características de pose en 11.": set(video.clave) <= claves11,
        "train con hogar 0..9 en todas las α": all(
            particiones[a].hogar.between(0, K - 1).all() for a in ALFAS
        ),
        "particiones cubren exactamente el train": all(
            set(particiones[a].archivo) == set(video[video.split == "train"].ruta_previa)
            for a in ALFAS
        ),
    }
    for nombre, ok in chequeos.items():
        print(f"  [{'OK' if ok else 'FALLA'}] {nombre}")
    if not all(chequeos.values()):
        raise SystemExit("Hay verificaciones que fallan: no se guarda nada.")

    video.to_csv(SALIDA / "manifiesto_video.csv", index=False)
    for alfa, p in particiones.items():
        p[["archivo", "label", "n_ventanas", "hogar", "grupo_fuente"]].to_csv(
            SALIDA / "manifiestos" / f"video_K{K}_alfa{alfa:g}.csv", index=False
        )
    test_global.to_csv(SALIDA / "manifiestos" / "video_test_global.csv", index=False)
    pd.concat(resumen_h).to_csv(SALIDA / "manifiestos" / "resumen_particiones.csv", index=False)
    meta[
        ["ruta", "archivo", "origen", "label", "conjunto", "n_ventanas", "grupo_fuente", "split"]
    ].rename(columns={"conjunto": "conjunto_anterior"}).to_csv(
        SALIDA / "grupos_fuente.csv", index=False
    )

    tam = meta.groupby("grupo_fuente").size()
    t = video.groupby(["split"]).etiqueta.agg(["size", "sum"])
    t_or = (
        video.assign(origen=video.ruta_previa.map(origen_de))
        .groupby(["split", "origen"])
        .etiqueta.agg(["size", "sum"])
    )
    res = {
        "semilla": SEMILLA,
        "umbral_visual": UMBRAL_VISUAL,
        "intentos": INTENTOS,
        "error_asignacion": round(error, 5),
        "enlaces_visuales": int(n_enlaces),
        "videos": int(len(meta)),
        "grupos": int(meta.grupo_fuente.nunique()),
        "grupos_por_origen": {o: int(g.grupo_fuente.nunique()) for o, g in meta.groupby("origen")},
        "grupos_mixtos_propio_RLVS": int((meta.groupby("grupo_fuente").origen.nunique() > 1).sum()),
        "videos_por_grupo": {
            "max": int(tam.max()),
            "media": round(float(tam.mean()), 3),
            "grupos_con_1_video": int((tam == 1).sum()),
        },
        "objetivo_ventanas": objetivo,
        "ventanas_por_split": {
            s: {
                "ventanas": int(r["size"]),
                "V": int(r["sum"]),
                "pct_V": round(r["sum"] / r["size"], 4),
            }
            for s, r in t.iterrows()
        },
        "ventanas_por_split_y_origen": {
            f"{s}/{o}": {"ventanas": int(r["size"]), "V": int(r["sum"])}
            for (s, o), r in t_or.iterrows()
        },
        "videos_por_split": {s: int((meta.split == s).sum()) for s in SPLITS},
        "grupos_por_split": {s: int(meta[meta.split == s].grupo_fuente.nunique()) for s in SPLITS},
        "verificaciones": chequeos,
        "sha256": {
            f: hashlib.sha256((SALIDA / f).read_bytes()).hexdigest()[:16]
            for f in ["manifiesto_video.csv", "grupos_fuente.csv"]
            + [f"manifiestos/video_K{K}_alfa{a:g}.csv" for a in ALFAS]
            + ["manifiestos/video_test_global.csv"]
        },
    }
    (SALIDA / "construccion.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in res.items() if k not in ("sha256", "verificaciones")},
            indent=1,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
