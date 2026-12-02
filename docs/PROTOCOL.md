# Protocolo experimental

Este documento organiza las etapas disponibles sin modificar sus arquitecturas, parámetros, semillas ni reglas de selección. Los formatos externos están en [DATASETS.md](DATASETS.md) y las limitaciones, en [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Las etapas que comparan con referencias anteriores requieren generar también esas referencias; no hay una ejecución automática completa desde datos públicos.

## 1. Entornos

Desde la raíz del repositorio, en PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .

py -3.12 -m venv .venv_tf
.venv_tf\Scripts\python.exe -m pip install -r requirements-tensorflow.txt
.venv_tf\Scripts\python.exe -m pip install --no-deps -e .
```

Active el entorno correspondiente antes de usar `python`. Para notebooks, instale `requirements-notebooks.txt` en el entorno que vaya a utilizar y abra `python -m jupyterlab`. La exploración GAN usa `requirements-exploratory.txt` en el entorno científico. FFmpeg se obtiene mediante `imageio-ffmpeg` o la instalación externa que detecta el código.

Configure las rutas con una copia privada de `configs/paths.toml` o variables de entorno. La instalación editable es necesaria también en los entornos de los subprocesos de perfilado y de los nodos Flower locales.

## 2. Preparación de audio y video públicos

En el entorno TensorFlow, ejecute en orden:

1. `experiments/preprocessing/audio/01_download_xd.ipynb`: obtiene audio XD-Violence, segmenta y construye el manifiesto.
2. `experiments/baseline/yamnet/02_train_yamnet.ipynb`: extrae embeddings y entrena la referencia Keras con folds por video. La referencia es un ensamble de cinco cabezas; la federación usa una cabeza PyTorch sobre los mismos embeddings, sin federar YAMNet.

En el entorno científico, ejecute los notebooks de `experiments/preprocessing/video/` en este orden:

1. `rwf_windows.ipynb`.
2. `rwf_split.ipynb`.
3. `rlvs_windows.ipynb`.
4. `rlvs_cv_split.ipynb`.

La cadena conserva los índices por archivo y las reglas originales de las ventanas. Las referencias sin audiovisuales recolectados utilizan además las etapas de `experiments/preprocessing/video_groups/`, `xd_video/` y `xd_windows/`, seguidas de los ejecutores de `experiments/baseline/reference/`. `03_yamnet_ventanas.py` se ejecuta en TensorFlow; los demás pasos de pose y entrenamiento, en el entorno científico.

## 3. Preparación fisiológica

La limpieza disponible se ejecuta con:

```powershell
python scripts/run.py experiments/preprocessing/physiological/clean_signals.py --input data/physiological/DATA_CRUDA --eda-output data/physiological/DATA_CRUDA/LIMPIA_EDA --ppg-output data/physiological/DATA_CRUDA/LIMPIA_PPG
```

Mantiene EDA fásica de 0.05–1 Hz, EDA tónica con corte a 0.05 Hz y PPG de 0.7–3.5 Hz. Después, `experiments/preprocessing/physiological/features_labels.ipynb` extrae características y construye las etiquetas a partir de las señales limpias y de los eventos alineados. La extracción conserva línea base temporal de 3 s y respuesta extendida 5 s tras el evento.

`recalcular_caracteristicas.py --help` describe la comprobación de características contra la tabla externa. No están disponibles todas las alineaciones ni todos los generadores de las tablas históricas consumidas por los hogares. Suministre las entradas verificadas en las rutas de DATASETS.md; no complete esta etapa con filas o señales inventadas.

## 4. Hogares, audiovisuales recolectados y maestro

Con los índices y tablas externos disponibles:

```powershell
python scripts/run.py experiments/preprocessing/homes/contar_ventanas_audio.py
python scripts/run.py experiments/preprocessing/homes/extraer_video_archivos.py
python -m movifed.simulation.particiones_federadas
python scripts/run.py experiments/federated/audio_fisio/preparar_audio_xdv.py
```

El particionado conserva K = 3, 5 y 10, α = 100, 1 y 0.5 y las tasas/repeticiones de hogares incompletos. Audio y video se reparten de forma independiente por archivo; fisiología se agrupa por sujeto.

Para los audiovisuales recolectados, ejecute `paso1_inventario.py` a `paso5_emparejar.py` de `experiments/preprocessing/collected/` en orden. El paso 4 requiere TensorFlow. El inventario conserva los grupos de escenas compartidas para evitar que un mismo contenido cruce los splits.

Construya el maestro y las características de pose:

```powershell
python scripts/run.py experiments/baseline/maestro/paso1_construir.py
python scripts/run.py experiments/baseline/pose/paso1_copiar_videos.py
python scripts/run.py experiments/baseline/pose/paso2_pose.py
python scripts/run.py experiments/baseline/pose/paso3_caracteristicas.py
```

## 5. Entrenamiento audiovisual

`experiments/baseline/maestro/paso2_entrenar.py` contiene referencias centralizadas, FedAvg/FedProx y variantes de sobremuestreo. Consulte sus opciones:

```powershell
python scripts/run.py experiments/baseline/maestro/paso2_entrenar.py --help
python scripts/run.py experiments/baseline/maestro/paso2_entrenar.py --corridas audio_centralizado_sm20 audio_fedavg_sm50 audio_fedprox_sm50
```

El segundo comando ejecuta las configuraciones de audio usadas por la fusión final. Para reproducir su **selección**, deben entrenarse también los candidatos sin sobremuestreo y con los niveles 20/50 definidos en `CORRIDAS`, `CORRIDAS_SM` y `CORRIDAS_FEDPROX`. Los candidatos VideoDSCNN permanecen como referencias comparativas.

Entrenamiento de las configuraciones finales de PoseTCN:

```powershell
python scripts/run.py experiments/baseline/pose/paso4_entrenar.py --corridas pose_centralizado_sm20
python scripts/run.py experiments/baseline/pose/paso4_entrenar.py --corridas pose_fedavg_sm20 pose_fedprox_sm20 --rondas 300 --sufijo _R300
```

El ejecutor conserva 50 rondas por defecto. La referencia centralizada mantiene ese valor; las corridas federadas finales solicitan 300 explícitamente. Las variantes candidatas siguen disponibles en `--help` y deben ejecutarse para repetir la comparación de selección.

Las referencias de fusión previas se obtienen con `experiments/multimodal/previous/inferencia.py` y `movifed/fusion/fusion.py`. El ajuste y la validación por hogares están en `ajuste_federado.py` y `validacion_hogares.py`. Con sus logits y los modelos disponibles, evalúe pose y audio:

```powershell
python scripts/run.py experiments/baseline/pose/paso5_evaluar.py --salida resultados_fedprox
```

## 6. Simulaciones y evaluación previa

```powershell
python scripts/run.py experiments/federated/audio_fisio/correr_plan.py bloque1 --listar
python scripts/run.py experiments/federated/audio_fisio/correr_plan.py bloque1 bloque2 bloque3
python scripts/run.py experiments/federated/pose/01_simulacion_pose.py --help
```

Los bloques cubren algoritmos, heterogeneidad, hogares incompletos y escalabilidad. La sensibilidad a μ es un bloque comparativo separado; no modifica el μ fijado para el protocolo principal.

| Etapa | Ejecutores |
|---|---|
| Desconexiones | `experiments/disconnections/01_simulacion_caida_intermitente.py` y sus pasos de comparación/umbrales |
| Ausencia de modalidades en fusión | `experiments/missing_modalities/fusion_hogares_incompletos.py` |
| Validación por personas y locales/globales | `experiments/evaluation/people/validacion_cruzada.py`, seguido de `analisis_ganancias.py` |
| Métricas por modalidad, split y escenario | `experiments/evaluation/metrics/` |
| Selección y comparación de umbrales | `experiments/evaluation/thresholds/` |

Los lectores de métricas necesitan los checkpoints y las predicciones de sus etapas previas. En particular, las evaluaciones `09_GPU_train_val_test_oficiales.py`, `10_GPU_mejorar_recall_umbral_oficiales.py` y los ejecutores de umbrales producen las referencias consultadas por los contrastes y por la cadena final.

## 7. Fisiológico 3A y fusión final

La cadena final reutiliza el motor de `movifed/federated/physiological/`. Mantiene Adam, lr 0.01, lote 64, una época local, 50 rondas, semilla 20260926 y FedProx μ = 0.01. Las evaluaciones intermedias se conservan porque influyen en el estado aleatorio del DataLoader.

Ejecute las etapas siguientes después de generar las referencias que comprueban:

1. `experiments/baseline/physiological_3a/01_variantes_fisio.py`: etiquetas y variantes, incluida 3A.
2. `experiments/federated/physiological/01_simulacion_fisio.py`: escenarios fisiológicos con validación por actores. Su modo `--verificar` contrasta el protocolo anterior sin esa separación; no equivale al entrenamiento final.
3. `experiments/final/01_fisio_3A.py`: referencia 3A sin normalización por persona.
4. `experiments/final/02_fusion.py` y `03_fusion_hogares_incompletos_3m.py`: fusión con 3A y modalidades incompletas.
5. `experiments/final/normalization/01_episodios.py`: comparación por episodio.
6. `experiments/final/normalization/02_normalizacion.py`: fisiológico 3A normalizado por persona y su fusión.
7. `experiments/final/normalization/06_escenarios_normalizado.py`: desconexiones, hogares incompletos y locales/globales normalizados.

La etiqueta A se construye separadamente de las siete entradas. La normalización usa DE muestral; las ventanas de línea base de prueba se excluyen de la evaluación. La selección de umbral de las rutas fisiológicas mantiene la división de selección/reporte con semilla 777.

## 8. Contrastes estadísticos

Ejecute `experiments/statistics/exportar_probabilidades_dashboard.py` y los notebooks `tests_framework.ipynb` y `tests_dashboard.ipynb` sobre las predicciones de sus respectivos escenarios. Se conservan bootstrap por grupos y corrección de Holm por familia.

`experiments/final/04_tablas_dashboard.py` reúne las tablas y contrastes con 3A. Después, `experiments/final/normalization/08_pruebas_capitulo_normalizado.py` incorpora los escenarios normalizados. Los nombres y esquemas históricos se mantienen para que los lectores de tablas coincidan; no es necesario un dashboard para ejecutar estos análisis.

## 9. Recursos y comunicación

`experiments/resource_profiling/` conserva los ejecutores de tamaño, latencia, RSS, EMD y contenido de FitRes. `experiments/federated/physiological/03_comunicacion.py` y `04_perfilado.py` evalúan las variantes fisiológicas. Para el perfilado con dos runtimes, configure:

```powershell
$env:MOVIFED_PYTHON_TORCH = (Resolve-Path .venv\Scripts\python.exe).Path
$env:MOVIFED_PYTHON_TF = (Resolve-Path .venv_tf\Scripts\python.exe).Path
```

Las aplicaciones Flower están en `experiments/transport/plain/`, `physiological/` y `secure/`, con sus propios `pyproject.toml`. Instale el paquete raíz en los entornos de los nodos locales. Los generadores de credenciales y la configuración de Flower se ejecutan expresamente por el investigador; no se incluyen claves ni certificados.

El medidor común conserva los clientes y cálculos de los tres escenarios:

```powershell
python scripts/run.py experiments/transport/medir_transporte.py --escenario plain --help
python scripts/run.py experiments/transport/medir_transporte.py --escenario physiological --help
python scripts/run.py experiments/transport/medir_transporte.py --escenario secure --modalidad audio --help
```

Al ejecutarlo sin `--help`, el proxy utiliza por defecto `127.0.0.1:9192` hacia `127.0.0.1:9092`. Las marcas `--marcar inicio`, `--marcar fin` y `--detener` conservan el comportamiento del experimento. No mezcle las carpetas de salida entre escenarios. El transporte seguro de audio/video mide perturbaciones de pesos; no entrena esos clasificadores.

## 10. Segundo caso y exploración GAN

El segundo caso conserva el sistema evidencial externo en `movifed/second_case/external/`. Con sus predicciones OOF y la selección privada de participantes disponibles, ejecute en orden `01_hogares.py`, `02_experimentos.py`, `03_resumir.py`, `04_semaforo.py` y `05_resumir_semaforo.py` de `experiments/second_case/`. Sus opciones se consultan con `--help` cuando están disponibles.

Las cuatro GAN de `experiments/exploratory/gan/` son una exploración documentada y separada. Sus productos se guardan bajo la caché exploratoria. No son un prerrequisito ni una fuente de entrenamiento de los modelos finales.
