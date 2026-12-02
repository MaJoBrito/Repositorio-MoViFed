"""Resuelve rutas actuales conservando las identidades históricas utilizadas en los nombres de
caché.
"""

_PREFIJOS = (
    ("01_Datos/video/rwf2000_y_sinteticos", "1. Generación de Data Sintetica"),
    ("01_Datos/video/rlvs", "3.1 Validación Externa (RLVS)"),
)
_RLVS_FISICO_ANTERIOR = "3.1 Dataset RLVS"


def identidad_ruta(ruta):
    """Restaura el string exacto usado por MD5 antes del traslado."""
    ruta = str(ruta)
    for actual, anterior in _PREFIJOS:
        ruta = ruta.replace(actual, anterior)
        ruta = ruta.replace(actual.replace("/", "\\"), anterior)
    return ruta


def ruta_actual(ruta):
    """Resuelve un índice histórico al abrir el archivo en el almacenamiento externo."""
    ruta = str(ruta)
    for actual, anterior in _PREFIJOS:
        ruta = ruta.replace(anterior, actual)
    return ruta.replace(_RLVS_FISICO_ANTERIOR, _PREFIJOS[1][0])


def ruta_legacy_local(ruta):
    """Conserva también el árbol de videos copiados al disco local del equipo GPU."""
    return identidad_ruta(ruta).replace(_PREFIJOS[1][1], _RLVS_FISICO_ANTERIOR)
