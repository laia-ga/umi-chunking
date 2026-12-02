# Ground truth para evaluación RAG

Esta rama conserva la evolución experimental del ground truth médico utilizado
para comparar chunking y retrieval sobre documentos JSON y Markdown. Su objetivo
es reproducir experimentos anteriores y facilitar otros nuevos; no representa un
pipeline único ni un benchmark clínicamente validado.

La herramienta mantenida activamente es la generación de preguntas a partir del
corpus propio. Los demás datasets, scripts y configuraciones se conservan sobre
todo por su valor experimental. La cronología y sus limitaciones se explican en
[Evolución experimental del ground truth](docs/ground_truth_experiments.md).

## Instalación

Desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
```

Además de las dependencias de [requirements.txt](requirements.txt), algunas
operaciones requieren servicios o recursos externos:

- un endpoint compatible con la API de OpenAI para generar preguntas reales;
- acceso a Hugging Face, o una caché local, para descargar los modelos;
- un servidor Qdrant accesible con los datos de
  [indexing_config.json](configs/indexing_config.json);
- CPU o GPU suficiente para generar embeddings. La GPU es opcional.

La generación real usa `OPENAI_API_KEY`; `OPENAI_BASE_URL` y `OPENAI_MODEL`
permiten cambiar el endpoint y el modelo.

## Estructura principal

```text
chunking/                    # chunking jerárquico de documentos JSON
configs/                     # configuración de chunking, indexación y retrieval
docs/                        # evolución y limitaciones de los experimentos
data/raw/                    # corpus JSON y Markdown
data/ground_truth/
  datasets/                  # datasets médicos externos
  experiments/               # experimentos históricos
  generated/                 # selección y preguntas generadas desde el corpus
  metadata/                  # categorías históricas de especialidad
scripts/
  ground_truth/              # selección, generación y utilidades históricas
  run_indexing.py
  run_retrieval.py
output/                      # chunks, índices y resultados locales no versionados
```

Los comandos siguientes se ejecutan desde la raíz del repositorio.

## Selección y generación de preguntas

### Seleccionar documentos

El selector recorre las subcarpetas inmediatas de `data/raw/json/`. El nombre de
cada carpeta es la única fuente de verdad para la especialidad. La selección es
reproducible, se equilibra por tipo documental cuando es posible y distribuye el
objetivo total entre los documentos mediante la columna `questions_target`.

Los valores predeterminados son cinco documentos por especialidad, 200 preguntas
y semilla `42`. Para crear una selección de trabajo sin sobrescribir la histórica:

```bash
python scripts/ground_truth/question_generation/select_documents_for_question_generation.py --output-dir output/ground_truth_selection
```

El resultado contiene `selected_documents.csv` y `selection_manifest.json`. La
salida predeterminada es `data/ground_truth/generated/selection/`; si sus archivos
ya existen, el script se detiene salvo que se indique explícitamente
`--overwrite`.

### Generar preguntas

El generador consume exclusivamente un CSV de selección. Por defecto utiliza
`data/ground_truth/generated/selection/selected_documents.csv`, que conserva la
muestra histórica de 20 guidelines. Ejecutar el selector actual permite crear
una muestra nueva equilibrada por tipos documentales cuando el corpus lo permite;
se puede pasar al generador mediante `--selected-docs`. Cada fila debe incluir
`relative_path` y un `questions_target` entero no negativo.

Prueba sin llamadas al modelo:

```bash
python scripts/ground_truth/question_generation/generate_questions_from_selected_documents.py --format json --dry-run --output output/question_generation/dry_run.jsonl
```

Generación real con una selección alternativa:

```bash
python scripts/ground_truth/question_generation/generate_questions_from_selected_documents.py --selected-docs output/ground_truth_selection/selected_documents.csv --format json --output output/question_generation/generated_questions.jsonl
```

`--format` admite `json`, `markdown` y `both`; el valor predeterminado es
`json`. El objetivo corresponde al documento lógico: con `both` se reparte entre
las representaciones disponibles. Si falta el formato solicitado, el script
avisa y contabiliza el déficit sin sustituirlo. `--max-questions-per-doc` aplica
un límite opcional; si se omite, se respeta `questions_target`.

Las salidas explícitas no se sobrescriben. Si se omite `--output`, se crea una
subcarpeta distinta para cada ejecución bajo
`data/ground_truth/generated/question_generation/`, diferenciando `dry-run` de
generaciones reales.

## Chunking, indexación y retrieval

Esta rama ejecuta chunking jerárquico únicamente sobre `data/raw/json/`. El valor
`chunk_fold` compartido por chunking e indexación es `bge_m3_512_8192`.

```bash
python -m chunking.run_JSON --workers 4
```

`--workers` controla los documentos procesados en paralelo y utiliza `1` por
defecto. Los chunks se guardan en
`output/chunking/bge_m3_512_8192/json/chunk_results/`; las métricas y el resumen
se escriben junto a ellos. El proceso reutiliza su caché salvo con `--no-cache`.
Si cambia o se elimina un documento del corpus, sus archivos de chunks antiguos
pueden permanecer en la carpeta de salida: el chunker no limpia artefactos que ya
no corresponden al corpus actual.

La indexación normaliza los chunks, calcula embeddings e inserta los vectores en
Qdrant:

```bash
python scripts/run_indexing.py
```

[indexing_config.json](configs/indexing_config.json) centraliza `chunk_fold`, el
modelo `BAAI/bge-m3`, la normalización de embeddings, la colección de Qdrant y
los parámetros de indexación. La ejecución completa elimina y recrea la colección
configurada antes de insertar los puntos. `--normalize-only` evita la indexación;
`--index-only` reutiliza el JSONL normalizado existente.

El retrieval general se ejecuta con:

```bash
python scripts/run_retrieval.py retrieval_config.json --workers 4 --batch-size 16
```

El primer argumento selecciona uno de los JSON de `configs/`. Retrieval usa el
modelo y `normalize_embeddings` de [indexing_config.json](configs/indexing_config.json),
elige CPU o GPU automáticamente y conserva en la salida todos los metadatos de
las preguntas. Los filtros aplicados se registran aparte como
`retrieval_document_type` y `retrieval_format`.

Los resultados se guardan bajo `output/retrieval/<colección>/` con el modelo, el
tipo documental cuando procede, el dataset y `top_k` en el nombre. Con la
configuración general actual, el nombre es
`retrieval_bge_m3_ground_truth_filtered_top_k_1.json`.

[retrieval_config.json](configs/retrieval_config.json) es la configuración
general. Las configuraciones específicas de ficha técnica, guideline y paper se
conservan para reproducir los primeros experimentos y pueden referirse a
estrategias históricas que esta rama ya no genera.

## Notas de reproducibilidad

- Las rutas relativas presuponen que los comandos se ejecutan desde la raíz.
- La selección es reproducible con `--seed`; las respuestas de un modelo pueden
  variar entre ejecuciones.
- Los artefactos de `data/ground_truth/` no deben sobrescribirse para lanzar una
  prueba nueva; utilice `output/` o una ruta explícita distinta.
