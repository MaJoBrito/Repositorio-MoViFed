"""Características de interacción corporal y clasificador temporal PoseTCN.

YOLOv8n-pose permanece congelado; solo se entrena y federa el clasificador sobre sus
características.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from movifed.paths import ROOT, DATA_ROOT, CACHE_ROOT

AQUI = ROOT / "experiments/baseline/pose"
RAIZ = ROOT
from movifed.utils.rutas_compatibilidad import identidad_ruta, ruta_actual, ruta_legacy_local
import movifed.simulation.maestro as MA  # noqa: E402

LOCAL = CACHE_ROOT / "esqueletos"
VIDEOS_PREVIOS = LOCAL / "videos_previos"  # Copia local de los originales (dataset propio + RLVS)
VIDEOS_RECOLECTADOS = CACHE_ROOT / "recoleccion" / "videos"
POSES = LOCAL / "poses"  # Un .npz por video con la pose de los frames necesarios
SALIDA = AQUI / "salida"
YOLO_PESOS = LOCAL / "yolov8n-pose.pt"
SEMILLA = MA.SEMILLA

FPS, FRAMES, LADO = 15, 45, 640  # 15 FPS, ventanas de 45 frames; lado mayor a 640 px
MAX_PERSONAS_GUARDADAS = 4  # Por frame, las de mayor confianza
PERSONAS_MODELO = 2  # El clasificador usa las 2 principales de la ventana
CONF_MIN = 0.25

# Puntos COCO: 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas, 11-12 caderas,
# 13-14 rodillas, 15-16 tobillos. Para el volteo horizontal se intercambian izquierda y derecha.
ESPEJO = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
CABEZA, HOMBROS, MUNECAS, CADERAS = [0, 1, 2, 3, 4], [5, 6], [9, 10], [11, 12]


def ruta_local_previa(ruta_colab):
    """Localiza en la caché el video del índice, conservando su identidad histórica."""
    r = ruta_legacy_local(ruta_colab)
    rel = r[r.find("MOVIFED -TESIS/") + len("MOVIFED -TESIS/") :]
    p = VIDEOS_PREVIOS / rel
    if len(str(p)) > 240:  # Nombres muy largos superan el límite de 260 caracteres de Windows
        import hashlib

        p = (
            VIDEOS_PREVIOS
            / "_nombres_largos"
            / (hashlib.md5(identidad_ruta(ruta_colab).encode()).hexdigest() + Path(rel).suffix)
        )
    return p


def ruta_drive_previa(ruta_colab):
    r = ruta_actual(ruta_colab)
    rel = r[r.find("MOVIFED -TESIS/") + len("MOVIFED -TESIS/") :]
    p = DATA_ROOT / rel.removeprefix("01_Datos/")
    if p.exists():
        return p
    # Nombres con caracteres no ASCII mal codificados: se busca por la cola ASCII del nombre en la misma carpeta
    cola = (
        p.name[max(i for i, ch in enumerate(p.name) if ord(ch) > 127) + 1 :]
        if any(ord(c) > 127 for c in p.name)
        else p.name
    )
    candidatos = (
        [q for q in p.parent.iterdir() if q.name.endswith(cola)] if p.parent.exists() else []
    )
    if len(candidatos) != 1:
        raise FileNotFoundError(
            f"no se encontró (o es ambiguo) el original de {ruta_colab}: {candidatos}"
        )
    return candidatos[0]


def id_video(fuente, ref):
    """Identificador estable del video (nombre del .npz de poses)."""
    import hashlib

    return hashlib.md5(f"{fuente}|{identidad_ruta(ref)}".encode()).hexdigest()


def caracteristicas_ventana(kp, cajas):
    """Convierte kp [T, P, 17, 3] y cajas [T, P, 5] en características [T, 179].

    Selecciona dos personas y las asocia entre cuadros por proximidad. Centra las coordenadas en
    las caderas y escala por la mediana de altura de las cajas. Incluye confianza, velocidad,
    presencia y distancias entre personas.
    """
    T = kp.shape[0]
    presentes = cajas[..., 4] > CONF_MIN
    area = (cajas[..., 2] - cajas[..., 0]) * (cajas[..., 3] - cajas[..., 1]) * presentes
    # Pistas: se inicializan con el frame de más detecciones y se propagan por cercanía
    centro = np.stack(
        [(cajas[..., 0] + cajas[..., 2]) / 2, (cajas[..., 1] + cajas[..., 3]) / 2], -1
    )
    pista_kp = np.zeros((T, PERSONAS_MODELO, 17, 3), np.float32)
    pista_ok = np.zeros((T, PERSONAS_MODELO), bool)
    pista_c = np.zeros((T, PERSONAS_MODELO, 2), np.float32)
    alturas = []
    t0 = int(np.argmax(area.sum(1)))
    orden0 = np.argsort(-area[t0])[:PERSONAS_MODELO]
    ultimo = [centro[t0, j] if presentes[t0, j] else None for j in orden0]
    for t in list(range(t0, T)) + list(range(t0 - 1, -1, -1)):
        if t == t0 - 1:  # Al volver hacia atrás se reinicia desde t0
            ultimo = [pista_c[t0, k] if pista_ok[t0, k] else None for k in range(PERSONAS_MODELO)]
        libres = [j for j in range(kp.shape[1]) if presentes[t, j]]
        for k in range(PERSONAS_MODELO):
            if not libres:
                break
            if ultimo[k] is None:
                j = max(libres, key=lambda j: area[t, j])
            else:
                j = min(libres, key=lambda j: np.linalg.norm(centro[t, j] - ultimo[k]))
            libres.remove(j)
            pista_kp[t, k], pista_ok[t, k], pista_c[t, k] = kp[t, j], True, centro[t, j]
            ultimo[k] = centro[t, j]
            alturas.append(cajas[t, j, 3] - cajas[t, j, 1])
    if not pista_ok.any():
        return np.zeros((T, num_caracteristicas()), np.float32)

    escala = max(float(np.median(alturas)), 1.0)
    caderas = pista_kp[:, :, CADERAS, :2].mean(2)  # [T, 2, 2]
    origen = caderas[pista_ok].mean(0)
    xy = (pista_kp[..., :2] - origen) / escala  # [T, 2, 17, 2]
    conf = pista_kp[..., 2]
    xy[~pista_ok] = 0.0
    conf[~pista_ok] = 0.0
    vel = np.zeros_like(xy)
    ambos = pista_ok[1:] & pista_ok[:-1]
    vel[1:][ambos] = xy[1:][ambos] - xy[:-1][ambos]

    # Interacción entre las 2 personas
    inter = np.zeros((T, 6), np.float32)
    juntos = pista_ok.all(1)
    if juntos.any():
        c = xy[:, :, HOMBROS + CADERAS].mean(2)  # Centro del torso [T, 2, 2]
        inter[:, 0] = np.linalg.norm(c[:, 0] - c[:, 1], axis=-1)
        for a, b, col in ((0, 1, 1), (1, 0, 2)):
            objetivo = xy[:, b, CABEZA + HOMBROS + CADERAS]  # [T, 9, 2]
            d = np.linalg.norm(xy[:, a, MUNECAS][:, :, None] - objetivo[:, None], axis=-1)
            inter[:, col] = d.min((1, 2))
        vc = np.zeros_like(c)
        vc[1:] = c[1:] - c[:-1]
        inter[:, 3] = np.linalg.norm(vc[:, 0] - vc[:, 1], axis=-1)  # Velocidad relativa
        inter[:, 4] = np.linalg.norm(vel[:, 0], axis=-1).mean(-1)  # Energía de movimiento
        inter[:, 5] = np.linalg.norm(vel[:, 1], axis=-1).mean(-1)
        inter[~juntos] = 0.0
    por_persona = np.concatenate(
        [
            xy.reshape(T, PERSONAS_MODELO, -1),
            conf,
            vel.reshape(T, PERSONAS_MODELO, -1),
            pista_ok[..., None].astype(np.float32),
        ],
        -1,
    )  # [T, 2, 34+17+34+1]
    return np.concatenate(
        [por_persona.reshape(T, -1), inter, juntos[:, None].astype(np.float32)], -1
    ).astype(np.float32)


def num_caracteristicas():
    return PERSONAS_MODELO * (34 + 17 + 34 + 1) + 6 + 1


def espejar(x):
    """Volteo horizontal de un lote de características [N, T, F]: x -> -x e izquierda <-> derecha."""
    x = x.clone()
    n = 34 + 17 + 34 + 1
    for k in range(PERSONAS_MODELO):
        b = k * n
        xy = x[..., b : b + 34].reshape(*x.shape[:-1], 17, 2)[..., ESPEJO, :]
        xy[..., 0] = -xy[..., 0]
        x[..., b : b + 34] = xy.reshape(*x.shape[:-1], 34)
        x[..., b + 34 : b + 51] = x[..., b + 34 : b + 51][..., ESPEJO]
        v = x[..., b + 51 : b + 85].reshape(*x.shape[:-1], 17, 2)[..., ESPEJO, :]
        v[..., 0] = -v[..., 0]
        x[..., b + 51 : b + 85] = v.reshape(*x.shape[:-1], 34)
    return x


class PoseTCN(nn.Module):
    """Clasificador temporal pequeño sobre la secuencia de características de pose (45 x F).
    Convoluciones 1D en el tiempo (dilatadas) + pooling medio y máximo. Devuelve el logit."""

    def __init__(self, f=None, canales=64):
        super().__init__()
        f = f or num_caracteristicas()
        self.norm = nn.LayerNorm(f)
        self.red = nn.Sequential(
            nn.Conv1d(f, canales, 5, padding=2),
            nn.BatchNorm1d(canales),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(canales, canales, 5, padding=4, dilation=2),
            nn.BatchNorm1d(canales),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(canales, canales, 5, padding=8, dilation=4),
            nn.BatchNorm1d(canales),
            nn.ReLU(),
        )
        self.salida = nn.Linear(2 * canales, 1)

    def forward(self, x):  # X: [N, T, F]
        h = self.red(self.norm(x).transpose(1, 2))
        return self.salida(torch.cat([h.mean(-1), h.amax(-1)], 1))
