# Reproducibilidad

## Entornos y configuración

Los requirements conservan las versiones documentadas por el proyecto. El entorno científico de referencia utiliza Python 3.12.10. PyTorch y TensorFlow se instalan por separado porque sus archivos fijan versiones distintas de NumPy y Protobuf. No se ha comprobado la resolución completa de ambos entornos en todas las plataformas.

Las comprobaciones ligeras se ejecutaron con Python 3.14 y PyTorch 2.10 en CPU. TensorFlow no está instalado en ese intérprete. Esto permite comprobar funciones e importaciones disponibles, pero deja pendiente validar la instalación exacta de los entornos de referencia y ejecutar sus etapas con las entradas externas.

`configs/paths.toml` contiene únicamente rutas predeterminadas relativas. Para ajustes privados utilice `configs/paths.local.toml` mediante `MOVIFED_CONFIG` o las variables `MOVIFED_DATA_ROOT`, `MOVIFED_CACHE_ROOT` y `MOVIFED_SECOND_CASE_ROOT`. Las rutas relativas se resuelven desde la raíz del repositorio. El perfilado con dos runtimes requiere `MOVIFED_PYTHON_TORCH` y `MOVIFED_PYTHON_TF`.

La identidad histórica de los índices se mantiene al calcular MD5. Cambiar los textos identificadores, el orden de las filas o la asignación de archivos puede impedir la reutilización de cachés y la comparación con las referencias.

## Configuraciones del protocolo

| Componente | Configuración conservada |
|---|---|
| Fisiológico 3A | Siete entradas, etiqueta A y regresión logística |
| Entrenamiento fisiológico de referencia | Adam, lr 0.01, lote 64, una época local, 50 rondas, semilla 20260926 y FedProx μ = 0.01 |
| Normalización por persona | DE muestral; línea base neutral cuando existe y reglas separadas para entrenamiento/prueba |
| Dirichlet | α = 100, 1 y 0.5; K = 3, 5 y 10; reparto audiovisual por archivo de origen |
| PoseTCN | Referencia centralizada de 50 rondas; corridas federadas finales de 300 rondas solicitadas explícitamente |
| Umbral binario | `p > τ`; 181 candidatos entre 0.05 y 0.95, con el menor umbral en empate |
| Fusión | Temperatura y pesos ajustados en validación; renormalización entre modalidades presentes; NaN si faltan todas |

Los planes y los ejecutores son la definición de cada escenario. Las variantes comparativas conservan parámetros propios: no deben sustituirse por una configuración única. En particular, el motor fisiológico de referencia mantiene el orden de DataLoader y de las evaluaciones intermedias, que consume estado aleatorio y afecta al barajado posterior. Semillas fijas no garantizan igualdad bit a bit entre hardware y versiones distintas de las bibliotecas.

## Entradas que faltan

La distribución excluye datasets, señales, grabaciones, características, predicciones y pesos. Además, las fuentes disponibles no contienen todos los archivos de alineación ni todos los generadores de las tablas fisiológicas históricas. Los notebooks permiten ejecutar las etapas presentes, pero no reconstruir toda la cadena a partir de datos públicos. Consulte [DATASETS.md](DATASETS.md) para los contratos de entrada.

El segundo caso depende también de predicciones OOF y de la selección de participantes del sistema externo. No se suministran esos registros ni se generan reemplazos sintéticos para completarlos.

## Límites de evaluación

- **Simulación:** los clientes de entrenamiento se ejecutan secuencialmente dentro de un proceso. Las pruebas locales Flower y el transporte TCP son experimentos separados; no validan un despliegue remoto ni las restricciones de hogares reales.
- **Fusión fisiológica:** las señales no están sincronizadas con los audiovisuales recolectados. Se emparejan por clase, sujeto de referencia y split, con reemplazo. Usar la clase para construir ese emparejamiento limita su interpretación; promediar esos sorteos por episodio puede sobrestimar la evaluación. La activación fisiológica es un proxy, no una anotación directa de violencia.
- **Etiquetas y validación:** la etiqueta A conserva z por actor y K-means ajustado con los actores de entrenamiento. Su estandarización por actor utiliza los eventos de ese actor, incluidos los de prueba. Algunas rutas reservan actores para validación; la cadena final selecciona umbrales en una mitad del test y reporta en la otra, con semilla 777. Esa división no equivale a una validación independiente por actor o por video.
- **Normalización:** entrenamiento y prueba construyen sus líneas base de forma distinta. Las ventanas de base de prueba se excluyen de la evaluación; se mantienen los descartes por DE no definida. Algunas estadísticas se calculan antes de retirar los hogares sin modalidad, según el protocolo de simulación.
- **Comunicación:** la serialización incluye todos los tensores del `state_dict`, también buffers como media y desvío. Inspeccionar FitRes no demuestra privacidad formal ni resistencia a ataques de inferencia. El cálculo `2 · K · bytes(FitRes)` estima tráfico bajo la convención del experimento y no mide una tasa sostenida de enlace.
- **Transporte seguro:** el cliente fisiológico entrena; los clientes de audio y video perturban pesos para medir mensajes. No deben interpretarse como entrenamientos audiovisuales distribuidos.
- **Recursos:** latencia, RSS, afinidad y tipos de núcleo dependen del hardware y del sistema operativo. Se conserva el muestreo del protocolo; su ejecución debe documentar equipo, runtimes e hilos. No se han vuelto a medir recursos ni tráfico de red para preparar esta distribución.
- **Supuestos de entrada:** el contador de audio histórico utiliza archivos PCM, cabecera de 44 bytes y conversión desde 44.1 kHz, con una comprobación muestral. La preparación de embeddings presupone manifiestos no vacíos con rutas válidas. Estos supuestos se mantienen y deben comprobarse con los datos externos.

No se modifican estos procedimientos para resolver sus limitaciones. El marco corresponde a una implementación de investigación evaluada en simulación, no a un sistema validado para su uso en hogares reales.

## Comprobaciones sin datos

```powershell
python -B scripts/check_repository.py
python -B -m unittest discover -s tests -v
python scripts/run.py experiments/federated/audio_fisio/correr_plan.py bloque1 --listar
```

La comprobación de publicación revisa fuentes, imports, documentación enlazada, patrones de credenciales y metadatos/salidas de notebooks. Las pruebas usan entradas pequeñas en memoria; no sustituyen una reproducción numérica de los entrenamientos. TensorFlow, los pesos externos, las señales reales, TLS y las mediciones de red requieren sus entornos y entradas específicos.

## Atribución y licencia

El metamodelo externo conserva la referencia a Han et al. (2022). Los notebooks estadísticos conservan las referencias a DeLong et al., Holm y Robin et al. Los notebooks exploratorios indican que sigue pendiente una referencia para la arquitectura GAN; no se inventa una atribución.

No se asigna una licencia general al repositorio. La metadata de licencia ya presente en las aplicaciones de transporte se conserva; su alcance y los derechos del código reutilizado deben revisarse antes de publicar.
