# MoViFed

## Descripción del proyecto

MoViFed es el código de investigación del trabajo de titulación **Marco de Aprendizaje Federado Multimodal para la Detección Automática de Violencia Física Doméstica en Dispositivos Edge**. Estudia clasificadores por modalidad, entrenamiento federado y fusión tardía en un entorno simulado. No constituye un sistema validado para su despliegue en hogares reales.

## Arquitectura general

- **Audio:** YAMNet congelado y una cabeza de clasificación sobre sus embeddings.
- **Video:** YOLOv8n-pose congelado y un clasificador temporal PoseTCN.
- **Fisiología:** siete características EDA/PPG del modelo 3A, normalizadas por persona, y regresión logística.

Los hogares entrenan por modalidad con FedAvg o FedProx. La decisión combina probabilidades calibradas, renormaliza los pesos entre modalidades disponibles y aplica un umbral elegido según el protocolo de validación.

## Estructura del repositorio

```text
movifed/       Modelos, señales, federación, particiones, fusión y métricas
experiments/   Preparación, entrenamiento, escenarios y evaluación
configs/       Rutas y planes experimentales
scripts/       Ejecutor y comprobación de publicación
tests/         Pruebas pequeñas sin datasets
docs/          Protocolo, fuentes de datos y reproducibilidad
```

El segundo caso de aplicación está en `experiments/second_case/`. Las GAN se conservan como exploración en `experiments/exploratory/gan/`; sus datos sintéticos no se utilizaron para entrenar los modelos definitivos.

## Requisitos e instalación

El entorno científico documentado utiliza Python 3.12.10. Desde la raíz, en PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

YAMNet requiere **otro entorno**, instalado con `requirements-tensorflow.txt`. No mezcle los requirements de PyTorch y TensorFlow: fijan versiones diferentes de NumPy y Protobuf. La instalación de ambos entornos y las opciones para notebooks están en [PROTOCOL.md](docs/PROTOCOL.md).

## Configuración de datos externos

No se distribuyen datos, características, predicciones ni pesos. Consulte los formatos y fuentes en [DATASETS.md](docs/DATASETS.md). Para configurar rutas sin guardar información local en archivos versionados:

```powershell
Copy-Item configs/paths.toml configs/paths.local.toml
$env:MOVIFED_CONFIG = "configs/paths.local.toml"
```

Edite esa copia local. También puede definir `MOVIFED_DATA_ROOT`, `MOVIFED_CACHE_ROOT` y `MOVIFED_SECOND_CASE_ROOT`.

## Ejecución

El [protocolo experimental](docs/PROTOCOL.md) indica el orden de preparación, entrenamiento por modalidad, simulación, fusión y evaluación. Para consultar los ejecutores y revisar el plan sin entrenar:

```powershell
python scripts/run.py --list
python scripts/run.py experiments/federated/audio_fisio/correr_plan.py bloque1 --listar
python -B scripts/check_repository.py
python -B -m unittest discover -s tests -v
```

## Reproducibilidad y limitaciones

Los clientes de la simulación se ejecutan secuencialmente. La fisiología se empareja con los audiovisuales por clase, sin sincronización real. Además, faltan algunas alineaciones y fuentes de las tablas fisiológicas históricas: el repositorio no permite reconstruir toda la cadena únicamente con datos públicos. [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) detalla estas limitaciones y las diferencias entre protocolos.

No se ha definido una licencia general. Su aprobación corresponde a las autoras y debe considerar las dependencias y el código reutilizado.

## Autores

- María José Brito Machicela.
- Andrea Jackeline Maza Parapi.

## Citación

Los metadatos de título y autoría están en [CITATION.cff](CITATION.cff). No se incluyen DOI, fecha de publicación ni URL de repositorio sin verificar.
