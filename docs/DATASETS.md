# Fuentes y formatos de datos

Los datasets y sus derivados se proporcionan por separado. Esta distribución no concede acceso a datos privados ni establece licencias sobre los datasets externos.

## Fuentes utilizadas

| Fuente | Uso en el código | Referencia de acceso |
|---|---|---|
| XD-Violence | Preparación de audio, embeddings YAMNet y referencias audiovisuales | [Sitio del dataset](https://roc-ng.github.io/XD-Violence/) y [espejo identificado en el código](https://huggingface.co/datasets/jherng/xd-violence) |
| RWF-2000 | Ventanas y referencias de video | [Repositorio del dataset](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) |
| RLVS | Ventanas y referencias de video | [Página identificada en el proyecto](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) |
| Audiovisuales del caso de estudio | Inventario, ventanas y partición por grupos de personas | No se distribuyen; su uso debe acordarse con los responsables de los datos. |
| Señales EDA/PPG y eventos alineados | Características y etiquetas fisiológicas | No se distribuyen; requieren las señales y alineaciones autorizadas. |
| Predicciones OOF del sistema externo | Segundo caso: metamodelo evidencial y semáforo | No se distribuyen; deben provenir del sistema externo y de su selección de participantes. |

Las fuentes locales no contienen una especificación completa de las condiciones de redistribución de cada dataset. Consulte las condiciones de sus responsables antes de descargar, utilizar o compartir sus archivos. Los enlaces anteriores identifican las fuentes empleadas; este repositorio no las redistribuye.

## Directorios esperados

Las rutas siguientes son relativas a `MOVIFED_DATA_ROOT`. Los nombres históricos se conservan para que los cargadores y los índices coincidan.

| Ruta | Contenido externo requerido |
|---|---|
| `audio/xd_violence/xdviolence_audio_16k/` | WAV de audio XD-Violence extraído por el notebook de preparación |
| `audio/xd_violence/embeddings/` | Embeddings y etiquetas generados por el notebook YAMNet |
| `audio/xd_violence/tfhub_cache/` | SavedModel YAMNet; los consumidores esperan el identificador de caché presente en el código |
| `video/rwf2000_y_sinteticos/Data Sintetica Video/Data Original Video/` | Videos originales del índice RWF-2000; el nombre del contenedor no implica uso de sintéticos en el entrenamiento final |
| `video/rwf2000_y_sinteticos/Data Sintetica Audio/Dataser Original Audio/` | Audio original requerido para construir los hogares históricos |
| `video/rlvs/RLVS_raw/` | Videos RLVS |
| `video/entrenamiento_previo/` | Índices de ventanas y particiones generados por los notebooks de video |
| `datos_recolectados/originales/Videos Finales/` | Audiovisuales autorizados del caso de estudio |
| `physiological/DATA_CRUDA/` | CSV crudos EmotiBit y señales limpias |
| `physiological/resultados_alineacion/` | Eventos con su alineación temporal a las señales |
| `senales_fisiologicas/modelos_y_features/SEÑALES_FISIO/` | `dataset_etiquetado_v2.csv`, `features_fisio.csv` y `probabilidades_riesgo_oof.csv` del protocolo fisiológico |

No se incluyen filas de ejemplo extraídas de participantes. Los manifiestos, índices, embeddings y tablas OOF también contienen información derivada y deben permanecer fuera del repositorio público.

## Contratos de entrada

**Audio y video.** El preprocesamiento recolectado usa audio mono a 16 kHz y ventanas audiovisuales de 3 s. Los clips de video contienen 45 cuadros RGB de 224 × 224; las poses se procesan por separado con YOLOv8n-pose. Los embeddings YAMNet tienen 1024 componentes. Los notebooks de cada fuente conservan sus reglas de segmentación, etiquetas y partición.

**Señales limpias.** Los cargadores esperan `Time_Sec` y columnas como `EDA_Phasic`, `EDA_Tonic` y `PPG_Infrared`. La frecuencia se obtiene de las marcas temporales. La extracción por evento necesita `start_sec_signal` y `end_sec_signal`; esas alineaciones no pueden inferirse únicamente de las señales.

**Tablas fisiológicas.** Se requieren índices codificados de actor y emoción, tiempos del evento y las once características definidas por `FISIO_FEATURES`. La variante 3A utiliza `eda_scl_mean`, `eda_scl_slope`, `eda_scr_amp_mean`, `eda_scr_latency`, `ppg_hr_max`, `ppg_rmssd` y `delta_eda_scl`. Las cuatro características restantes se utilizan para construir la etiqueta y se excluyen de sus entradas. Los códigos de las particiones son referencias del protocolo; no se incluye su correspondencia con identidades personales.

La tabla OOF histórica se consulta para agrupar sujetos en hogares. No aporta probabilidades como características del clasificador 3A. No están disponibles todos los generadores de esas tablas y de sus alineaciones; deben suministrarse por separado en los formatos esperados, sin reemplazarlas por datos inventados.

**Segundo caso.** Bajo `MOVIFED_SECOND_CASE_ROOT/datos_replay/` se esperan los archivos OOF definidos en `movifed/second_case/external/config.py`. Además, `cohort.toml` debe contener la selección del protocolo externo mediante `participant_groups.excluded_from_victim`. El esquema sin identificadores está en [second_case_cohort.example.toml](../configs/second_case_cohort.example.toml). La ausencia de esa selección genera un error; no se elige una cohorte sustituta.

## Pesos y productos de ejecución

YAMNet y YOLOv8n-pose requieren sus pesos externos. Los demás pesos se obtienen mediante los entrenamientos del protocolo. Los archivos generados se guardan en `salida/`, `resultados*/`, `manifiestos/` y la caché configurada; `.gitignore` los excluye. Antes de publicar cambios, ejecute `python -B scripts/check_repository.py`, especialmente si utilizó notebooks.
