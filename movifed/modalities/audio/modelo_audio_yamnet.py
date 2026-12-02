"""YAMNet congelado y ensamble de cinco cabezas Keras sobre embeddings de 1024 dimensiones.

Esta es la referencia centralizada; la federación usa la cabeza PyTorch de
movifed.federated.modelos.
"""

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from movifed.paths import ROOT, DATA_ROOT

AQUI = ROOT / "experiments/baseline/yamnet"
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
SR = 16000
WINDOW_SEC = 3.0
N_SAMPLES_PER_WINDOW = int(SR * WINDOW_SEC)
N_FOLDS = 5

_yamnet_layer = None


def _obtener_yamnet():
    global _yamnet_layer
    if _yamnet_layer is None:
        _yamnet_layer = hub.KerasLayer(YAMNET_HANDLE, trainable=False, name="yamnet")
        assert len(_yamnet_layer.weights) == 0, (
            "YAMNet ya no debería tener pesos entrenables -- si este assert falla, TF-Hub cambió "
            "el módulo; revisar si ahora sí se puede hacer fine-tuning real."
        )
    return _yamnet_layer


@tf.function
def _embed_batch(waveforms):
    yamnet_layer = _obtener_yamnet()

    def _uno(w):
        _, emb, _ = yamnet_layer(w)
        return tf.reduce_mean(
            emb, axis=0
        )  # Promedio de los embeddings temporales de YAMNet en cada ventana de 3 s.

    return tf.map_fn(_uno, waveforms, fn_output_signature=tf.float32)


def extraer_embedding(waveforms):
    """Embeddings [B, 1024] para audio mono [B, 48000] float32 a 16 kHz."""
    waveforms = tf.constant(np.asarray(waveforms, dtype=np.float32))
    return _embed_batch(waveforms).numpy()


def _construir_cabeza():
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1024,)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="sigmoid", name="fight_prob"),
        ],
        name="cabeza_xdviolence",
    )


def cargar_ensamble():
    """Carga las 5 cabezas del ensamble (cv_fold0..4.weights.h5). YAMNet se resuelve una sola vez
    (perezoso, compartido por las 5)."""
    _obtener_yamnet()
    modelos = []
    for i in range(N_FOLDS):
        m = _construir_cabeza()
        m(tf.zeros((1, 1024)))  # Fuerza la construcción antes de cargar pesos
        m.load_weights(str(DATA_ROOT / "audio/xd_violence/checkpoints" / f"cv_fold{i}.weights.h5"))
        modelos.append(m)
    return modelos


def predecir_proba(modelos, waveforms, batch_size=256):
    """Probabilidad de Violencia por ventana, promediando las 5 cabezas del ensamble.
    `waveforms`: array (B, 48000) float32, mono, 16 kHz."""
    emb = extraer_embedding(waveforms)
    probs = [m.predict(emb, batch_size=batch_size, verbose=0).ravel() for m in modelos]
    return np.mean(probs, axis=0)


# El umbral se carga de la calibración sobre predicciones out-of-fold.
UMBRAL_DECISION_POR_VENTANA = 0.505
UMBRAL_DECISION_POR_VIDEO_PROMEDIO = 0.465
