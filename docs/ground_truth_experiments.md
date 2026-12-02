# Evolución experimental del ground truth

## Alcance

Esta rama documenta varias etapas de construcción de un ground truth médico para
evaluar retrieval en un sistema RAG. Los conjuntos se utilizaron en experimentos
de comparación entre documentos JSON y Markdown. Son artefactos experimentales,
no versiones sucesivas de un benchmark clínicamente validado ni pasos obligatorios
de un único pipeline.

La generación de preguntas desde el corpus propio es la herramienta que se sigue
utilizando activamente. El resto de los scripts, configuraciones y datasets se
conservan principalmente para estudiar y reproducir los experimentos anteriores.

## Evolución

### 1. Generación inicial por tipo documental

Los primeros experimentos generaron preguntas para distintos tipos documentales.
En `data/ground_truth/experiments/early_qa/` se conservan un conjunto general de
1.500 preguntas y tres conjuntos de 500 preguntas para fichas técnicas,
guidelines y papers. La revisión del conjunto general detectó preguntas que
incluían la respuesta en su propio enunciado, por lo que estos archivos se
mantienen como antecedente y no como ground truth recomendado.

Las fichas técnicas solo estaban disponibles en JSON. Las configuraciones de
retrieval específicas por tipo documental pertenecen a esta etapa y se conservan
aunque algunas de sus estrategias ya no se produzcan en la rama actual.

### 2. Incorporación y filtrado de datasets médicos

Se descargaron MedMCQA, MedQA y S-MedQA. El archivo combinado histórico,
`data/ground_truth/datasets/combined/ground_truth_MedMCQA_MedQA.jsonl`, contiene
188.803 registros —el recuento real del archivo conservado— procedentes de
MedMCQA `dev` y de S-MedQA `test` y
`validation`.

Después se filtraron las preguntas por las combinaciones de especialidad y
subespecialidad definidas en `data/ground_truth/metadata/ground_truth_categories.csv`.
El artefacto resultante,
`data/ground_truth/experiments/curated/ground_truth_filtered.jsonl`, contiene
10.548 preguntas.

### 3. Selección mediante retrieval

Para priorizar preguntas relacionadas con el contenido del corpus se utilizó
chunking JSON porque ya se habían observado buenos resultados con este formato y
porque las fichas técnicas solo estaban disponibles en JSON. Los embeddings se
generaron con `BAAI/bge-m3`, el primer modelo probado en estos experimentos; su
permanencia en esta rama no implica que se seleccionara como el mejor tras una
comparación de modelos.

Cada pregunta filtrada se empleó como consulta de retrieval. A partir de la
similitud con los chunks del corpus se conservaron las preguntas con mayor score,
manteniendo el mismo número para cada una de las cuatro categorías de
especialidad. `data/ground_truth/experiments/retrieval_selection/4n_questions.jsonl`
conserva 4.000 preguntas, 1.000 por categoría.

Este procedimiento favorece preguntas recuperables por la combinación concreta
de chunking y embeddings utilizada para seleccionarlas. Por tanto, una evaluación
posterior del mismo sistema puede estar sesgada a su favor y no debe interpretarse
como una medida independiente de su calidad.

### 4. Equilibrado y limpieza

Una selección posterior produjo
`data/ground_truth/experiments/curated/397_questions.jsonl`, con 397 preguntas
por categoría y 1.588 en total. El proceso de limpieza eliminó preguntas de tipo
`except`, `false` o equivalentes, cualquier respuesta cuyo texto contuviera
`above`, casi duplicados y grupos de preguntas similares con respuestas
contradictorias.

El resultado `data/ground_truth/experiments/cleaned/clean_questions.jsonl`
contiene 1.269 preguntas. También se conserva
`data/ground_truth/experiments/cleaned/clean_questions_200.jsonl`, una muestra
equilibrada de 200 preguntas, 50 por categoría.

### 5. Preguntas generadas desde el corpus propio

Finalmente se optó por seleccionar documentos del corpus y generar preguntas
directamente a partir de su contenido. Este enfoque permite controlar el origen
documental y es la línea de trabajo activa en la rama. En los experimentos, estas
preguntas dieron mejores resultados que los conjuntos anteriores, lo que sugirió
que la calidad y cobertura del ground truth podían ser factores relevantes.

El primer experimento conservado generó 200 preguntas a partir de 20 documentos
de tipo `guideline`. Los resultados se almacenan en
`data/ground_truth/generated/question_generation/initial_200_questions/generated_questions.jsonl`.
En la misma carpeta, `shareable_question_dataset.jsonl` contiene una versión
simplificada de las mismas preguntas: conserva los identificadores, preguntas,
respuestas y metadatos principales, pero omite algunos campos técnicos y utiliza
`document_title` y `source_path` como nombres más descriptivos. Ambos archivos
cumplen el contrato mínimo del retrieval actual.

El último experimento realizado está en
`data/ground_truth/generated/question_generation/urology-o_atxuyy/generated_questions.jsonl`:
216 preguntas de urología generadas a partir de 54 documentos. De ellas, 148
proceden de JSON y 68 de Markdown. Este archivo ya utiliza `gold_answer`, pero
precede a algunos de los metadatos de trazabilidad añadidos después al generador.
Sí es compatible con el retrieval actual porque contiene `question_id`,
`question` y `gold_answer`.

La comparación realizada entre las dos representaciones obtuvo mejores resultados
con JSON. Esta observación corresponde a los experimentos efectuados y no implica
que JSON sea superior para cualquier corpus o metodología. El generador conserva
`json`, `markdown` y `both` para permitir nuevas comparaciones; las fichas técnicas
siguen estando disponibles únicamente en JSON.

## Migración de la selección histórica

La selección histórica de 20 documentos se migró tras organizar el corpus por
carpetas de especialidad. Se actualizaron las rutas y especialidades, pero se
conservaron los mismos documentos, títulos, tipos, objetivos de preguntas, orden
y semilla; no se realizó una nueva selección.

## Limitaciones y trabajo pendiente

- Las preguntas generadas automáticamente requieren validación clínica y de
  respondibilidad.
- La selección mediante similitud puede introducir sesgo hacia el sistema que
  produjo los scores.
- La comparación JSON/Markdown realizada no demuestra una ventaja universal de
  una representación.
- Los artefactos conservados no permiten reconstruir todos los parámetros de
  ejecución ni las métricas no versionadas de la comparación JSON/Markdown.
