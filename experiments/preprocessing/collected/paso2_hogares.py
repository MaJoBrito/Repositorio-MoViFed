"""Asigna personas a hogares y reparte splits y referencias fisiológicas con semilla fija."""

import numpy as np
import pandas as pd

import configs.collected as C

SPLITS = list(C.PROPORCIONES)


def armar_hogares(personas, rng):
    if len(personas) % C.PERSONAS_POR_HOGAR:
        raise SystemExit(
            f"{len(personas)} personas no se dividen en hogares de {C.PERSONAS_POR_HOGAR}"
        )
    orden = rng.permutation(sorted(personas))
    return pd.DataFrame({"persona": orden, "hogar": np.arange(len(orden)) // C.PERSONAS_POR_HOGAR})


def asignar_splits(ok, rng):
    """Grupo -> split. Avanza por personas en orden aleatorio; cada grupo libre va al split con más
    déficit respecto a la proporción objetivo de esa persona y clase (cuenta lo que ya asignó la pareja)."""
    split_de = {}
    for persona in rng.permutation(sorted(ok.persona.unique())):
        filas = ok[ok.persona == persona]
        for clase in ("V", "N"):
            grupos = filas[filas.clase == clase].grupo.unique()
            cuenta = {s: 0 for s in SPLITS}
            for g in grupos:
                if g in split_de:
                    cuenta[split_de[g]] += 1
            libres = [g for g in rng.permutation(grupos) if g not in split_de]
            for g in libres:
                total = sum(cuenta.values()) + 1
                s = max(SPLITS, key=lambda s: C.PROPORCIONES[s] * total - cuenta[s])
                split_de[g] = s
                cuenta[s] += 1
    return split_de


def repartir_fisio(fisio, personas, splits_de_fila, rng):
    """Reparte filas fisiológicas en partes iguales entre personas, por split y por etiqueta.
    El orden de las personas rota en cada bloque para que los sobrantes no caigan siempre en las mismas."""
    asign = []
    for split in SPLITS:
        pool = fisio[splits_de_fila == split]
        for etiqueta in (0, 1):
            idx = rng.permutation(pool.index[(pool.riesgo_bin_true == etiqueta).values])
            orden = list(rng.permutation(personas))
            for j, fila in enumerate(idx):
                asign.append((fila, orden[j % len(orden)], split))
    return pd.DataFrame(asign, columns=["fila_fisio", "persona", "split"])


def main():
    rng = np.random.default_rng(C.SEMILLA)
    inv = pd.read_csv(C.SALIDA / "inventario.csv")
    ok = inv[inv.incluido].copy()

    hogares = armar_hogares(ok.persona.unique(), rng)
    split_de = asignar_splits(ok, rng)
    ok["split"] = ok.grupo.map(split_de)
    ok = ok.merge(hogares, on="persona")

    # Fisiológico: test = sujetos de la prueba global; train/val = el resto, 75/25 estratificado
    fisio = pd.read_csv(C.FISIO_CSV)
    split_fila = pd.Series("test", index=fisio.index)
    resto = fisio.index[~fisio.actor_id.isin(C.ACTORES_TEST_FISIO)]
    frac_val = C.PROPORCIONES["val"] / (C.PROPORCIONES["train"] + C.PROPORCIONES["val"])
    for etiqueta in (0, 1):
        idx = rng.permutation(resto[(fisio.riesgo_bin_true[resto] == etiqueta).values])
        n_val = round(len(idx) * frac_val)
        split_fila.loc[idx[:n_val]] = "val"
        split_fila.loc[idx[n_val:]] = "train"
    asign = repartir_fisio(fisio, sorted(ok.persona.unique()), split_fila, rng)
    asign = asign.merge(hogares, on="persona")
    asign["actor_id"] = fisio.actor_id[asign.fila_fisio].values
    asign["riesgo_bin_true"] = fisio.riesgo_bin_true[asign.fila_fisio].values

    hogares.sort_values(["hogar", "persona"]).to_csv(C.SALIDA / "hogares.csv", index=False)
    ok.to_csv(C.SALIDA / "inventario_particion.csv", index=False, encoding="utf-8")
    asign.sort_values(["hogar", "persona", "split"]).to_csv(
        C.SALIDA / "fisio_asignacion.csv", index=False
    )

    print("Hogares:")
    for h, g in hogares.groupby("hogar"):
        print(f"  hogar {h}: " + ", ".join(f"P{p:02d}" for p in sorted(g.persona)))
    print("\nVideos por hogar y split (V/N):")
    t = ok.pivot_table(
        index="hogar", columns=["split", "clase"], values="archivo", aggfunc="count", fill_value=0
    )
    print(t.to_string())
    print("\nFilas fisiológicas por hogar y split (Riesgo/No riesgo):")
    t = asign.pivot_table(
        index="hogar",
        columns=["split", "riesgo_bin_true"],
        values="fila_fisio",
        aggfunc="count",
        fill_value=0,
    )
    print(t.to_string())
    print(f"\nGuardado en {C.SALIDA}")


if __name__ == "__main__":
    main()
