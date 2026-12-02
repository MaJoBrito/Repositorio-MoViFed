"""Clasificadores y conversión de parámetros para la federación por modalidad."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv3d(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv3d(
            in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv3d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm3d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pointwise(self.depthwise(x))))


class VideoDSCNN(nn.Module):
    """Referencia convolucional 3D para la comparación con PoseTCN."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.block1 = DepthwiseSeparableConv3d(32, 64, stride=2)
        self.block2 = DepthwiseSeparableConv3d(64, 128, stride=2)
        self.block3 = DepthwiseSeparableConv3d(128, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc_embed = nn.Linear(128, 128)
        self.dropout = nn.Dropout(0.20)
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        x = self.block3(self.block2(self.block1(self.stem(x))))
        emb = F.relu(self.fc_embed(self.pool(x).flatten(1)))
        return self.classifier(self.dropout(emb))


class YamnetHead(nn.Module):
    """Cabeza PyTorch: embeddings [B, 1024] → logits [B, 1].

    Solo se federan sus parámetros; YAMNet se utiliza como extractor congelado.
    """

    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.red(x)


class RegresionLogistica(nn.Module):
    """Regresión logística sobre entradas estandarizadas.

    La media y el desvío son buffers y forman parte del state_dict serializado.
    """

    def __init__(self, media, desvio):
        super().__init__()
        self.register_buffer("media", torch.as_tensor(media, dtype=torch.float32))
        self.register_buffer("desvio", torch.as_tensor(desvio, dtype=torch.float32))
        self.lineal = nn.Linear(len(media), 1)

    def forward(self, x):
        return self.lineal((x - self.media) / self.desvio)


def crear_modelo(modalidad, media=None, desvio=None):
    if modalidad == "audio_xdv":
        return YamnetHead()
    if modalidad == "video":
        return VideoDSCNN()
    if modalidad == "fisio":
        return RegresionLogistica(media, desvio)
    raise ValueError(modalidad)


def obtener_parametros(modelo):
    return [v.detach().cpu().numpy() for v in modelo.state_dict().values()]


def cargar_parametros(modelo, parametros):
    sd = modelo.state_dict()
    nuevo = {k: torch.as_tensor(p, dtype=sd[k].dtype) for k, p in zip(sd.keys(), parametros)}
    modelo.load_state_dict(nuevo)
