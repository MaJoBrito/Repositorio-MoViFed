"""Arquitectura logística y serialización compartidas por el motor fisiológico de referencia."""

from movifed.federated.modelos import (
    RegresionLogistica,
    cargar_parametros as cargar_parametros,
    obtener_parametros as obtener_parametros,
)


def crear_modelo(modalidad, media=None, desvio=None):
    """Construye la regresión logística usada por las corridas fisiológicas."""
    if modalidad == "fisio":
        return RegresionLogistica(media, desvio)
    raise ValueError(modalidad)
