"""Normalización por persona de las siete entradas del fisiológico 3A.

La DE es muestral y las ventanas de línea base de prueba se marcan para excluirlas de
evaluación.
"""

import numpy as np
import pandas as pd

N_BASE = 3
NEUTRAL = 0


def normalizar(tabla, cols, prueba):
    """Devuelve la tabla normalizada (mismas filas; NaN donde la DE no existe), la máscara de ventanas de base de
    los actores de prueba y el detalle por actor."""
    t = tabla.copy()
    base_prueba = np.zeros(len(t), bool)
    info = []
    for a, d in tabla.groupby("actor_id"):
        neu = d[d.emotion_code == NEUTRAL]
        if len(neu):
            b, fuente = neu, "neutral"
        elif a not in prueba:
            b, fuente = d, "todas sus ventanas (entrenamiento)"
        else:
            b = (
                d.sort_values(["emotion_code", "start_sec_signal"])
                .groupby("emotion_code")
                .head(N_BASE)
            )
            fuente = f"primeras {N_BASE} ventanas de cada sesión"
        mu, de = b[cols].mean(), b[cols].std()
        assert not (de == 0).any(), f"actor {a}: DE 0 en {list(de[de == 0].index)}"
        t.loc[d.index, cols] = ((d[cols] - mu) / de).to_numpy()
        if a in prueba:
            base_prueba[tabla.index.get_indexer(b.index)] = True
        info.append(
            {
                "actor": int(a),
                "rol": "prueba" if a in prueba else "entrenamiento",
                "linea_base": fuente,
                "ventanas_base": len(b),
                "ventanas": len(d),
                "sesiones": int(d.emotion_code.nunique()),
                "de_definida": bool(de.notna().all()),
                "positivos_en_base": int(b["y_A"].sum()),
            }
        )
    return t, base_prueba, pd.DataFrame(info)
