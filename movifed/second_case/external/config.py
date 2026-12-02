"""Configuración del metamodelo evidencial y el semáforo del sistema externo.

La selección de participantes se carga junto a los datos privados del segundo caso.
"""

import tomllib

from movifed.paths import SECOND_CASE_ROOT

RAIZ = SECOND_CASE_ROOT

DIR_OOF = RAIZ / "datos_replay"  # predicciones fuera de pliegue (replay + entrenamiento)

OOF = {
    "audio_victima_60s": DIR_OOF / "audio_victima_oof_60s.csv",
    "audio_victima_clips": DIR_OOF / "audio_victima_oof_clips.csv",
    "audio_agresor_60s": DIR_OOF / "audio_agresor_oof_60s.csv",
    "audio_agresor_clips": DIR_OOF / "audio_agresor_oof_clips.csv",
    "fisiologico_loso": DIR_OOF / "fisiologico_oof_loso.csv",
    "fisiologico_test": DIR_OOF / "fisiologico_oof_test.csv",
    "texto_clips": DIR_OOF / "texto_oof_clips.csv",  # Predicciones OOF de la rama de texto externa.
    "video_clips": DIR_OOF / "video_oof_clips.csv",  # Nombre local del OOF de video externo.
    "egemaps_clips": DIR_OOF
    / "audio_egemaps_clips.csv",  # solo para el replay (enrutador de género)
}

GRUPOS = {
    "Neutral/Calma": [0, 1],
    "Alegría": [2, 3],
    "Miedo/Nervios": [5, 7],
    "Tristeza": [6],
    "Enojo": [8],
}

MARCO = list(GRUPOS)  # índices 0..4 del marco

_C, _A, _M, _T, _E = range(5)

CLASES = {
    "audio": {
        "Alegría": [_A],
        "Calma": [_C],
        "Enojo": [_E],
        "Miedo/Nervios": [_M],
        "Tristeza": [_T],
    },
    "fisiologico": {
        "Estrés/Tensión": [_M, _T, _E],
        "Excitación": [_A],
        "Calma/Desactivación": [_C],
    },
    "video": {"Neutral/Calma": [_C], "Alegría": [_A], "Miedo/Nervios": [_M], "Enojo": [_E]},
    # cabeza "emocion" de RoBERTuito (la que entra a la fusión); "surprise" no corresponde a ningún grupo → Ω
    "texto": {
        "anger": [_E],
        "disgust": [_T, _E],
        "fear": [_M],
        "joy": [_A],
        "others": [_C],
        "sadness": [_T],
        "surprise": [_C, _A, _M, _T, _E],
    },
}

RENOMBRE_FISIO = {
    "Alta_Negativa": "Estrés/Tensión",
    "Alta_Positiva": "Excitación",
    "Baja_Activacion": "Calma/Desactivación",
    "Estrés/Tensión": "Estrés/Tensión",
    "Excitación": "Excitación",
    "Baja activación": "Calma/Desactivación",
}

TEXTO_APRENDER_CON_ACTORES = (
    False  # La confiabilidad del texto se estima fuera de los datos actuados.
)

_cohort_file = SECOND_CASE_ROOT / "cohort.toml"
_cohort = tomllib.loads(_cohort_file.read_text(encoding="utf8")) if _cohort_file.exists() else {}
PARTICIPANTES_HOMBRES = _cohort.get("participant_groups", {}).get("excluded_from_victim")

MODALIDADES_VICTIMA = ["audio", "fisiologico", "video", "texto"]

HOP_S = 5.0  # cada cuánto decide el sistema (= duración de un clip de audio/video)

VENTANA_S = 60.0  # contexto que entra al metamodelo (igual que en el entrenamiento)

RIESGO_POR_EMOCION = {0: 0, 1: 0, 2: 0, 3: 0, 4: None, 5: 2, 6: 1, 7: 2, 8: 2}

RIESGO_POR_GRUPO = {"Neutral/Calma": 0, "Alegría": 0, "Miedo/Nervios": 2, "Tristeza": 1, "Enojo": 2}

COSTO_FN = 3.0

COSTO_FP = 1.0

COSTO_DUDA = 0.3

CUSUM_K = 0.5

CUSUM_H = 4.0

SEMILLA = 42

L2_META = 1e-2

CLIPS_BLOQUE = int(VENTANA_S // HOP_S)  # 12 clips de 5 s = 60 s
