"""Construye manifiestos del dataset maestro y comprueba la separación por archivo y grupo de
personas.
"""

import hashlib
import json

import numpy as np
import pandas as pd

import movifed.simulation.maestro as M

SPLITS = ("train", "val", "test")


def grupos_de_personas(inv):
    """Personas unidas por archivos idénticos (parejas que comparten escenas)."""
    padre = {}

    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    for _, g in inv.groupby("md5"):
        ps = list(g.persona)
        raiz(ps[0])
        for p in ps[1:]:
            padre[raiz(p)] = raiz(ps[0])
    raices = {}
    return {p: raices.setdefault(raiz(p), len(raices)) for p in sorted(inv.persona.unique())}


def asignar_grupos(unicas, rng):
    """Grupo de personas -> split, buscando 50/30/20 de ventanas y la misma proporción de V en los
    tres splits. Se prueban INTENTOS_SPLIT permutaciones; cada una se reparte en orden llenando el
    split con más déficit, y se elige la de menor error total."""
    por_grupo = unicas.groupby("grupo_personas").agg(n=("etiqueta", "size"), v=("etiqueta", "sum"))
    total, frac_v = por_grupo.n.sum(), por_grupo.v.sum() / por_grupo.n.sum()
    objetivo = {s: M.PROPORCION_RECOLECTADA[s] * total for s in SPLITS}
    mejor, mejor_error = None, np.inf
    grupos = por_grupo.index.to_numpy()
    for _ in range(M.INTENTOS_SPLIT):
        asign, n, v = {}, dict.fromkeys(SPLITS, 0), dict.fromkeys(SPLITS, 0)
        for g in rng.permutation(grupos):
            s = max(SPLITS, key=lambda s: (objetivo[s] - n[s]) / objetivo[s])
            asign[g] = s
            n[s] += por_grupo.n[g]
            v[s] += por_grupo.v[g]
        if min(n.values()) == 0:
            continue
        error = sum(abs(n[s] - objetivo[s]) / total for s in SPLITS) + sum(
            abs(v[s] / n[s] - frac_v) for s in SPLITS
        )
        if error < mejor_error:
            mejor, mejor_error = asign, error
    return mejor, mejor_error


def separar_val(archivos, n_objetivo, rng):
    """Archivos del pool previo para val: estratificado por clase, hasta n_objetivo ventanas."""
    elegidos = []
    total = archivos.n_ventanas.sum()
    for etiqueta, g in archivos.groupby("etiqueta"):
        meta, acum = n_objetivo * g.n_ventanas.sum() / total, 0
        for i in rng.permutation(g.index):
            if acum >= meta:
                break
            elegidos.append(archivos.archivo[i])
            acum += archivos.n_ventanas[i]
    return set(elegidos)


def main():
    rng = np.random.default_rng(M.SEMILLA)
    M.SALIDA.mkdir(exist_ok=True)
    verif = {}

    inv = pd.read_csv(M.RECOLECCION / "inventario.csv")
    inv = inv[inv.incluido]
    vf = pd.read_csv(M.RECOLECCION / "ventanas_fusion.csv")
    unicas = pd.read_csv(M.RECOLECCION / "ventanas_unicas.csv")
    unicas["idx_audio"] = np.arange(len(unicas))
    grupo_de = grupos_de_personas(inv)
    vf["grupo_personas"] = vf.persona.map(grupo_de)
    info = vf.groupby("clip_key").agg(
        etiqueta=("etiqueta", "first"),
        grupo_personas=("grupo_personas", "first"),
        n_grupos=("grupo_personas", "nunique"),
        n_etiquetas=("etiqueta", "nunique"),
        grupo_evento=("grupo", "first"),
        personas=("persona", lambda s: " ".join(map(str, sorted(set(s))))),
    )
    assert (info.n_grupos == 1).all(), "un clip pertenece a más de un grupo de personas"
    assert (info.n_etiquetas == 1).all(), "un clip tiene etiquetas distintas"
    unicas = unicas.join(info, on="clip_key")
    assert unicas.etiqueta.notna().all(), "hay ventanas únicas sin fila en ventanas_fusion"
    asign, error = asignar_grupos(unicas, rng)
    unicas["split"] = unicas.grupo_personas.map(asign)
    vf["split"] = vf.grupo_personas.map(asign)
    grupos = (
        pd.Series(grupo_de, name="grupo_personas")
        .rename_axis("persona")
        .reset_index()
        .assign(split=lambda d: d.grupo_personas.map(asign))
    )
    grupos.to_csv(M.SALIDA / "grupos_personas.csv", index=False)
    verif["error_asignacion_grupos"] = round(float(error), 4)

    vv = M.D._ventanas_video()
    filas_pool = [(r, s, etiqueta) for r, lst in vv["pool"].items() for (s, etiqueta) in lst]
    pool_v = pd.DataFrame(filas_pool, columns=["ruta", "inicio", "etiqueta"])
    test_v = pd.DataFrame(list(vv["test"]), columns=["ruta", "inicio", "etiqueta"])
    arch_v = (
        pool_v.groupby("ruta")
        .agg(n_ventanas=("etiqueta", "size"), etiqueta=("etiqueta", "first"))
        .reset_index()
    )
    arch_v = arch_v.rename(columns={"ruta": "archivo"})
    n_val_rec = int((unicas.split == "val").sum())
    val_arch_v = separar_val(arch_v, n_val_rec, rng)
    man_v = pd.read_csv(M.MANIFIESTOS_PREVIOS / f"video_K{M.K}_alfa{M.ALFA}.csv")
    hogar_v = dict(zip(man_v.archivo, man_v.hogar))

    filas = []
    for r in pool_v.itertuples():
        split = "val" if r.ruta in val_arch_v else "train"
        filas.append(
            {
                "fuente": "previa",
                "split": split,
                "hogar": hogar_v[r.ruta] if split == "train" else "",
                "clave": M.clave_previa(r.ruta, r.inicio),
                "ruta_previa": r.ruta,
                "inicio_previa": r.inicio,
                "etiqueta": int(r.etiqueta),
                "unidad": r.ruta,
                "idx_audio": "",
            }
        )
    for r in test_v.itertuples():
        filas.append(
            {
                "fuente": "previa",
                "split": "test",
                "hogar": "",
                "clave": M.clave_previa(r.ruta, r.inicio),
                "ruta_previa": r.ruta,
                "inicio_previa": r.inicio,
                "etiqueta": int(r.etiqueta),
                "unidad": r.ruta,
                "idx_audio": "",
            }
        )
    # Recolectada: train = una fila por (hogar, clip) de las personas del hogar; val/test = clips únicos
    tr = vf[vf.split == "train"].drop_duplicates(["hogar", "clip_key"])
    for r in tr.itertuples():
        filas.append(
            {
                "fuente": "recolectada",
                "split": "train",
                "hogar": int(r.hogar),
                "clave": r.clip_key,
                "ruta_previa": "",
                "inicio_previa": "",
                "etiqueta": int(r.etiqueta),
                "unidad": f"G{r.grupo_personas}",
                "idx_audio": int(r.idx_audio),
            }
        )
    for r in unicas[unicas.split != "train"].itertuples():
        filas.append(
            {
                "fuente": "recolectada",
                "split": r.split,
                "hogar": "",
                "clave": r.clip_key,
                "ruta_previa": "",
                "inicio_previa": "",
                "etiqueta": int(r.etiqueta),
                "unidad": f"G{r.grupo_personas}",
                "idx_audio": int(r.idx_audio),
            }
        )
    video = pd.DataFrame(filas)

    idx_pool = pd.read_csv(M.FEDERADO / "cache_audio_xdv" / "indice_pool.csv")
    idx_test = pd.read_csv(M.FEDERADO / "cache_audio_xdv" / "indice_test.csv")
    emb = M.embeddings_audio()
    lab_pool = M.torch.load(M.FEDERADO / "cache_audio_xdv" / "pool_cache.pt", weights_only=True)[
        "labels"
    ].numpy()
    lab_test = M.torch.load(M.FEDERADO / "cache_audio_xdv" / "test_cache.pt", weights_only=True)[
        "labels"
    ].numpy()
    idx_pool["etiqueta"] = [int(lab_pool[o]) for o in idx_pool.offset]
    val_arch_a = separar_val(idx_pool[["archivo", "n_ventanas", "etiqueta"]], n_val_rec, rng)
    man_a = pd.read_csv(M.MANIFIESTOS_PREVIOS / f"audio_xdv_K{M.K}_alfa{M.ALFA}.csv")
    hogar_a = dict(zip(man_a.archivo, man_a.hogar))
    filas = []
    for r in idx_pool.itertuples():
        split = "val" if r.archivo in val_arch_a else "train"
        for j in range(r.offset, r.offset + r.n_ventanas):
            filas.append(
                {
                    "fuente": "previa",
                    "split": split,
                    "hogar": hogar_a[r.archivo] if split == "train" else "",
                    "parte": "previa_pool",
                    "indice": j,
                    "etiqueta": int(lab_pool[j]),
                    "unidad": r.archivo,
                    "clave": "",
                }
            )
    for r in idx_test.itertuples():
        for j in range(r.offset, r.offset + r.n_ventanas):
            filas.append(
                {
                    "fuente": "previa",
                    "split": "test",
                    "hogar": "",
                    "parte": "previa_test",
                    "indice": j,
                    "etiqueta": int(lab_test[j]),
                    "unidad": r.archivo,
                    "clave": "",
                }
            )
    for r in video[video.fuente == "recolectada"].itertuples():  # Mismas ventanas que el video
        filas.append(
            {
                "fuente": "recolectada",
                "split": r.split,
                "hogar": r.hogar,
                "parte": "recolectada",
                "indice": int(r.idx_audio),
                "etiqueta": r.etiqueta,
                "unidad": r.unidad,
                "clave": r.clave,
            }
        )
    audio = pd.DataFrame(filas)

    asig = pd.read_csv(M.RECOLECCION / "fisio_asignacion.csv")
    fus = unicas[unicas.split != "train"][
        ["clip_key", "idx_audio", "split", "etiqueta", "grupo_personas", "grupo_evento", "personas"]
    ].copy()
    fus["persona_ref"] = fus.personas.str.split().str[0].astype(int)
    fus["fila_fisio"] = -1
    rngf = np.random.default_rng(M.SEMILLA + 1)
    for (persona, split, etiqueta), g in fus.groupby(["persona_ref", "split", "etiqueta"]):
        splits_f = ["test"] if split == "test" else ["train", "val"]  # Test: solo sujetos no vistos
        filas_f = asig[
            (asig.persona == persona)
            & asig.split.isin(splits_f)
            & (asig.riesgo_bin_true == etiqueta)
        ].fila_fisio.to_numpy()
        if len(filas_f) == 0:  # Queda en -1 y la verificación de abajo lo detecta
            continue
        orden = []
        while len(orden) < len(g):
            orden.extend(rngf.permutation(filas_f))
        fus.loc[g.index, "fila_fisio"] = orden[: len(g)]

    fis = pd.read_csv(
        M.RAIZ
        / "01_Datos/senales_fisiologicas/modelos_y_features"
        / "SEÑALES_FISIO"
        / "features_fisio.csv"
    )
    chequeos = {
        "grupo de personas en un solo split": grupos.groupby("grupo_personas").split.nunique().max()
        == 1,
        "persona en un solo split": vf.groupby("persona").split.nunique().max() == 1,
        "clip recolectado en un solo split": video[video.fuente == "recolectada"]
        .groupby("clave")
        .split.nunique()
        .max()
        == 1,
        "md5 recolectado en un solo split": vf.groupby("md5").split.nunique().max() == 1,
        "archivo previo de video en un solo split": video[video.fuente == "previa"]
        .groupby("unidad")
        .split.nunique()
        .max()
        == 1,
        "archivo previo de audio en un solo split": audio[audio.fuente == "previa"]
        .groupby("unidad")
        .split.nunique()
        .max()
        == 1,
        "test previo de video fuera del pool": not (set(test_v.ruta) & set(pool_v.ruta)),
        "test previo de audio fuera del pool": not (set(idx_test.archivo) & set(idx_pool.archivo)),
        "todo train tiene hogar 0..9": video[video.split == "train"]
        .hogar.astype(int)
        .between(0, M.K - 1)
        .all()
        and audio[audio.split == "train"].hogar.astype(int).between(0, M.K - 1).all(),
        "val/test sin hogar": (video[video.split != "train"].hogar == "").all(),
        "audio y video recolectados alineados": (
            audio[audio.fuente == "recolectada"].clave.to_numpy()
            == video[video.fuente == "recolectada"].clave.to_numpy()
        ).all(),
        "embeddings de audio en rango": all(
            audio[audio.parte == p].indice.max() < len(emb[p]) for p in emb
        ),
        "fisio emparejado con su clase": (fus.fila_fisio >= 0).all()
        and (
            fis.riesgo_bin_true.to_numpy()[fus.fila_fisio.to_numpy()] == fus.etiqueta.to_numpy()
        ).all(),
        "fisio de test solo de sujetos no vistos": fis.actor_id.to_numpy()[
            fus[fus.split == "test"].fila_fisio.to_numpy()
        ].tolist()
        and set(fis.actor_id.to_numpy()[fus[fus.split == "test"].fila_fisio.to_numpy()])
        <= set(M.D.P.ACTORES_TEST),
    }
    claves = video[["fuente", "clave"]].drop_duplicates()
    faltan = [c for f, c in claves.itertuples(index=False) if not M.ruta_clip(f, c).exists()]
    faltan_rec = [c for c in faltan if c in set(video[video.fuente == "recolectada"].clave)]
    chequeos["todos los clips recolectados en disco"] = not faltan_rec
    verif["clips_previos_fuera_de_la_copia_local"] = len(faltan) - len(faltan_rec)
    for nombre, ok in chequeos.items():
        print(f"  [{'OK' if ok else 'FALLA'}] {nombre}")
    verif["chequeos"] = {k: bool(v) for k, v in chequeos.items()}
    if not all(chequeos.values()):
        raise SystemExit("Hay verificaciones que fallan: no se guardan los manifiestos.")

    video.to_csv(M.SALIDA / "manifiesto_video.csv", index=False)
    audio.to_csv(M.SALIDA / "manifiesto_audio.csv", index=False)
    fus.to_csv(M.SALIDA / "fusion_recolectada.csv", index=False)

    def conteo(df):
        u = df.drop_duplicates(
            ["fuente", "split", "clave", "unidad", "indice"]
            if "indice" in df
            else ["fuente", "split", "clave"]
        )
        t = (
            u.groupby(["split", "fuente"])
            .etiqueta.agg(["size", "sum"])
            .rename(columns={"size": "ventanas", "sum": "V"})
        )
        return {
            f"{s}/{f}": {"ventanas": int(r.ventanas), "V": int(r.V)} for (s, f), r in t.iterrows()
        }

    resumen = {
        "semilla": M.SEMILLA,
        "proporcion_recolectada": M.PROPORCION_RECOLECTADA,
        "K": M.K,
        "alfa": M.ALFA,
        "grupos_por_split": {s: sorted(int(g) for g, x in asign.items() if x == s) for s in SPLITS},
        "personas_por_split": {
            s: sorted(int(p) for p in grupos[grupos.split == s].persona) for s in SPLITS
        },
        "ventanas_video_unicas": conteo(video),
        "ventanas_audio_unicas": conteo(audio),
        "verificaciones": verif,
        "sha256": {
            f: hashlib.sha256((M.SALIDA / f).read_bytes()).hexdigest()[:16]
            for f in (
                "manifiesto_video.csv",
                "manifiesto_audio.csv",
                "fusion_recolectada.csv",
                "grupos_personas.csv",
            )
        },
    }
    (M.SALIDA / "construccion.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nPersonas por split:", resumen["personas_por_split"])
    for mod in ("video", "audio"):
        print(f"\n{mod} (ventanas únicas por split y fuente; V = violentas):")
        for k, v in resumen[f"ventanas_{mod}_unicas"].items():
            print(f"  {k:<18} {v['ventanas']:>6}  V {v['V']:>5}  ({v['V'] / v['ventanas']:.0%})")
    print(
        f"\nClips previos que no están en la copia local (se leerán de Drive): {verif['clips_previos_fuera_de_la_copia_local']}"
    )
    for mod, df in (("video", video), ("audio", audio)):
        t = df[df.split == "train"].groupby(["hogar", "fuente"]).size().unstack(fill_value=0)
        print(f"\nVentanas de train por hogar ({mod}):\n{t.to_string()}")
    print(f"\nGuardado en {M.SALIDA}")


if __name__ == "__main__":
    main()
