
"""Genera preguntas clínicas desde el CSV producido por el selector.

Qué hace este script:
- lee el CSV de selección generado por select_documents_for_question_generation.py;
- valida por completo el CSV antes de realizar llamadas al modelo;
- abre cada documento seleccionado y, si existe, su representación equivalente;
- extrae su contenido relevante y se lo pasa al modelo LLM;
- genera preguntas clínicas con su respuesta corta;
- usa ``questions_target`` como objetivo por documento;
- permite generar desde JSON, Markdown o repartir el objetivo entre ambos;
- conserva en cada pregunta la especialidad, el tipo y la ruta de la fuente.

Las selecciones alternativas pueden indicarse con ``--selected-docs``. Las salidas
predeterminadas se escriben en directorios de ejecución distintos para dry-run y
generaciones reales, sin sobrescribir archivos existentes.

Uso típico con OpenAI:
    python scripts/ground_truth/question_generation/generate_questions_from_selected_documents.py

Modo de prueba sin llamar al modelo:
    python scripts/ground_truth/question_generation/generate_questions_from_selected_documents.py --dry-run

También se puede forzar un proveedor concreto si hace falta:
    python scripts/ground_truth/question_generation/generate_questions_from_selected_documents.py \
        --model gpt-4o-mini \
        --api-base https://api.openai.com/v1 \
        --api-key "$OPENAI_API_KEY"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from urllib import request
from urllib.error import HTTPError

from tqdm import tqdm

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency in some environments
    def load_dotenv(*_args, **_kwargs):
        return False

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
FORMATS = {"json": {".json"}, "markdown": {".md", ".markdown"}}
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SELECTED_DOCS = (
    REPO_ROOT
    / "data"
    / "ground_truth"
    / "generated"
    / "selection"
    / "selected_documents.csv"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data"
    / "ground_truth"
    / "generated"
    / "question_generation"
    / "generated_questions.jsonl"
)
REQUIRED_SELECTION_COLUMNS = {"relative_path", "questions_target"}
MAX_PROMPT_CHARACTERS = 30_000

load_dotenv(REPO_ROOT / ".env")

DEFAULT_API_BASE = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL") or os.environ.get("QUESTIONS_MODEL") or "gpt-5.6-luna"
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY") or ""


def normalize_text(value: Any) -> str:
    """Normaliza texto eliminando espaciados repetidos y cadenas vacías."""
    if value is None:
        return ""
    text = str(value).strip()
    return " ".join(text.split())


def recursive_text_extract(value: Any, max_depth: int = 6, depth: int = 0) -> list[str]:
    """Recorre un JSON recursivamente y extrae solo texto útil para el prompt."""
    if depth > max_depth:
        return []

    if isinstance(value, str):
        text = normalize_text(value)
        return [text] if text else []

    if isinstance(value, list):
        chunks: list[str] = []
        for item in value:
            chunks.extend(recursive_text_extract(item, max_depth, depth + 1))
        return chunks

    if isinstance(value, dict):
        chunks: list[str] = []
        for key, item in value.items():
            if key in {"_id", "id", "metadata", "source", "filename", "path", "relative_path"}:
                continue
            chunks.extend(recursive_text_extract(item, max_depth, depth + 1))
        return chunks

    return []


def load_selected_documents(csv_path: Path, raw_dir: Path) -> list[dict[str, Any]]:
    """Valida y carga el CSV de selección antes de generar preguntas."""
    csv_path = csv_path.resolve()
    raw_dir = raw_dir.resolve()

    if not csv_path.is_file():
        raise ValueError(f"No existe el CSV de selección: {csv_path}")
    if not raw_dir.is_dir():
        raise ValueError(f"No existe la raíz del corpus: {raw_dir}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing_headers = sorted(REQUIRED_SELECTION_COLUMNS - headers)
        if missing_headers:
            raise ValueError(
                "Faltan columnas obligatorias en el CSV: "
                + ", ".join(missing_headers)
            )

        rows: list[dict[str, Any]] = []
        seen_documents: set[tuple[str, str]] = set()

        for line_number, raw_row in enumerate(reader, start=2):
            row = {
                key: (value or "").strip()
                for key, value in raw_row.items()
                if key is not None
            }

            relative_path = row["relative_path"]
            if not relative_path:
                raise ValueError(f"Línea {line_number}: relative_path está vacío.")

            try:
                questions_target = int(row["questions_target"])
            except ValueError as exc:
                raise ValueError(
                    f"Línea {line_number}: questions_target debe ser un entero."
                ) from exc
            if questions_target < 0:
                raise ValueError(
                    f"Línea {line_number}: questions_target no puede ser negativo."
                )

            candidate = Path(relative_path)
            file_path = (
                candidate if candidate.is_absolute() else REPO_ROOT / candidate
            ).resolve()
            if not file_path.is_file():
                raise ValueError(
                    f"Línea {line_number}: no existe el documento {file_path}."
                )

            try:
                corpus_relative = file_path.relative_to(raw_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Línea {line_number}: {file_path} no está dentro de {raw_dir}."
                ) from exc

            if len(corpus_relative.parts) < 3:
                raise ValueError(
                    f"Línea {line_number}: la ruta debe incluir formato, "
                    "especialidad y nombre de archivo."
                )
            fmt, specialty = corpus_relative.parts[:2]
            if fmt not in FORMATS or file_path.suffix.lower() not in FORMATS[fmt]:
                raise ValueError(
                    f"Línea {line_number}: formato no soportado en {file_path}."
                )
            relative_name = Path(*corpus_relative.parts[2:]).with_suffix("")
            document_key = (specialty.casefold(), relative_name.as_posix().casefold())
            if document_key in seen_documents:
                raise ValueError(
                    f"Línea {line_number}: documento lógico duplicado: "
                    f"{specialty}/{relative_name.as_posix()}."
                )

            seen_documents.add(document_key)
            row["questions_target"] = questions_target
            row["file_path"] = file_path
            rows.append(row)

    return rows

def read_document(path):
    if path.suffix.lower() == ".json":
        return read_json_document(path)
    if path.suffix.lower() not in FORMATS["markdown"]:
        raise ValueError(f"Formato de documento no soportado: {path}")
    text = path.read_text(encoding="utf-8-sig")
    heading = re.search(r"^ {0,3}#[ \t]+(.+)$", text, flags=re.MULTILINE)
    title = heading.group(1).strip().rstrip("#").strip() if heading else path.stem
    return {"title": title, "content": text, "format": "markdown"}

def read_json_document(path: Path) -> dict[str, Any]:
    """Carga un documento JSON y valida que sea un diccionario."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"El archivo {path} no contiene un JSON dict: {type(payload).__name__}")
    return payload


def build_document_text(document: dict[str, Any]) -> str:
    """Extrae el contenido textual de documentos JSON y Markdown."""

    def extract_text(value: Any) -> str:
        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            return "\n".join(
                text
                for item in value
                if (text := extract_text(item))
            )

        if isinstance(value, dict):
            return "\n".join(
                f"{key}: {text}"
                for key, item in value.items()
                if (text := extract_text(item))
            )

        return ""

    if isinstance(document, str):
        return document.strip()

    if not isinstance(document, dict):
        return ""

    # Campos clínicos principales, en orden de prioridad
    priority_fields = [
        # Identificación del medicamento
        "medicine_name",
        "active_ingredient",
        "strength",
        "pharmaceutical_form",
        "route_of_administration",
        "composition",

        # Información clínica de fichas técnicas
        "clinical_indications",
        "clinical_posology",
        "clinical_contraindications",
        "clinical_warnings",
        "clinical_interactions",
        "clinical_pregnancy",
        "clinical_adverse",
        "clinical_overdose",

        # Farmacología
        "pharmacology",
        "pharmaceutical",

        # Información regulatoria
        "marketing_authorisation_holder",
        "marketing_authorisation_number",

        # Artículos y guías clínicas
        "clinical_background",
        "objectives",
        "clinical_question",
        "population",
        "interventions",
        "comparators",
        "outcomes",
        "main_findings",
        "secondary_results",
        "safety_results",
        "clinical_implications",
        "practice_implications",
        "main_conclusion",
        "narrative_summary",
        "document_sections",
        "content",
    ]

    parts = []

    for field in priority_fields:
        if field in document:
            text = extract_text(document[field])
            if text:
                parts.append(f"{field}:\n{text}")

    if parts:
        return "\n\n".join(parts)

    # Si no se encuentran los campos habituales,
    # extraer recursivamente el contenido del JSON.
    return "\n".join(recursive_text_extract(document))


def build_prompt(document: dict[str, Any], specialty: str, doc_type: str, max_questions: int) -> str:
    """Configura el prompt para generar preguntas clínicas y respuestas de referencia."""
    title = normalize_text(
        document.get("title")
        or document.get("metadata", {}).get("title")
        or "Documento médico"
    )
    text = build_document_text(document)
    if len(text) > MAX_PROMPT_CHARACTERS:
        print(
            "AVISO: el contenido del documento se truncará de "
            f"{len(text)} a {MAX_PROMPT_CHARACTERS} caracteres para el prompt."
        )
    clean_text = text[:MAX_PROMPT_CHARACTERS]

    print("\n--- CONTENIDO EXTRAÍDO ---")
    print("Título:", title)
    print("Caracteres extraídos:", len(text))
    print("Primeros 500 caracteres:")
    print(repr(text[:500]))
    print("--------------------------\n")

    return f"""Eres un experto en medicina y en evaluación de sistemas RAG (retrieval-augmented generation).

Tu objetivo es generar preguntas clínicas realistas, similares a las que formularía un profesional sanitario al consultar un chatbot especializado en medicina.

Utiliza el documento suministrado exclusivamente como fuente de información para identificar preguntas relevantes y elaborar sus respuestas de referencia.

Genera exactamente {max_questions} preguntas clínicas.

INSTRUCCIONES PARA UN TEST DE RAG:

1. FORMULACIÓN DE LAS PREGUNTAS
- Formula preguntas autónomas, naturales y clínicamente relevantes, como las que podría realizar un médico durante su práctica asistencial o al consultar información científica.
- Las preguntas deben poder entenderse sin conocer el documento del que proceden.
- Las preguntas deben abordar directamente cuestiones clínicas o científicas, no el contenido de un documento como tal.
- No utilices expresiones como "según el documento", "qué se menciona", "qué describe el texto", "qué indica el artículo" o "qué recomienda esta guía".
- Incluye el contexto clínico necesario para que cada pregunta sea suficientemente específica y no resulte ambigua.

2. SELECCIÓN DEL CONTENIDO
- Todas las preguntas deben poder responderse utilizando exclusivamente información explícita del documento suministrado.
- Prioriza información clínica concreta y verificable: recomendaciones, indicaciones, contraindicaciones, criterios diagnósticos, manejo, seguimiento, riesgos, criterios de exclusión o evidencia relevante, resultados, procedimientos, riesgos, características de enfermedades y evidencia científica.
- Evita preguntas demasiado generales, triviales, redundantes o con múltiples interpretaciones.
- No generes varias preguntas que puedan responderse esencialmente con la misma información.
- Si el documento contiene información muy específica, formula preguntas igualmente específicas, sin ampliar su alcance mediante conocimiento externo.
- Procura que las preguntas evalúen aspectos diferentes del contenido.

3. RESPUESTAS DE REFERENCIA
- Cada respuesta debe responder directamente a su pregunta.
- Utiliza únicamente la evidencia presente en el documento.
- Incluye la información necesaria para que la respuesta sea precisa y verificable, sin añadir conocimiento externo.

4. VALIDACIÓN FINAL
Antes de devolver las preguntas, comprueba que:
- Cada pregunta podría formularse a un chatbot clínico sin mencionar ni conocer el documento original.
- Ninguna pregunta hace referencia al documento, artículo, estudio, texto o guía como objeto de consulta.
- La respuesta está respaldada por información explícita del documento.
- La pregunta es suficientemente específica para tener una respuesta de referencia clara.

FORMATO DE SALIDA:
- Devuelve exclusivamente un JSON válido con una lista de objetos.
- Cada objeto debe tener exactamente estos campos:
  {{
    "question": "pregunta clínica autónoma, clara y específica",
    "gold_answer": "respuesta de referencia basada exclusivamente en la evidencia suministrada"
  }}
- No incluyas markdown ni bloques de código.
- Genera exactamente {max_questions} preguntas por documento siempre que exista información suficiente.

Especialidad: {specialty}
Tipo de documento: {doc_type}
Título: {title}

Texto del documento:
{clean_text}
"""

def extract_json_payload(content: str) -> list[dict[str, Any]]:
    """Extrae una lista de preguntas desde contenido JSON o markdown con bloques JSON."""
    stripped = content.strip()
    if not stripped:
        return []
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if match:
        stripped = match.group(1)
    payload = json.loads(stripped)
    if isinstance(payload, dict):
        if isinstance(payload.get("questions"), list):
            return payload["questions"]
        if isinstance(payload.get("data"), list):
            return payload["data"]
        if isinstance(payload.get("items"), list):
            return payload["items"]
        return [payload]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"La respuesta del modelo no tenía el formato JSON esperado: {type(payload).__name__}")

def call_model(prompt: str, model: str, api_base: str, api_key: str) -> list[dict[str, Any]]:
    """Llama al endpoint compatible con OpenAI para obtener las preguntas."""
    url = api_base.rstrip("/") + "/chat/completions"
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Eres un asistente clínico que responde con JSON válido."},
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 6000,
    }
    payload = json.dumps(data).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        usage = body.get("usage", {})

        print("\n--- INFORMACIÓN DE GENERACIÓN ---")
        print("Motivo de finalización:", choice.get("finish_reason"))
        print("Tokens de entrada:", usage.get("prompt_tokens"))
        print("Tokens de salida:", usage.get("completion_tokens"))
        print(
            "Tokens de razonamiento:",
            usage.get("completion_tokens_details", {}).get("reasoning_tokens")
        )
        print("--------------------------------\n")

    except HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        print(f"\nError HTTP {e.code} al llamar al modelo {model}")
        print(f"Detalle de la API: {error_body}")
        raise
    message = body["choices"][0]["message"]["content"]
    items = extract_json_payload(message)
    return items

def build_mock_questions(document: dict[str, Any], specialty: str, doc_type: str, max_questions: int) -> list[dict[str, Any]]:
    """Genera un ejemplo local reproducible para validar sin llamar al modelo."""
    title = normalize_text(document.get("title") or document.get("metadata", {}).get("title") or "Documento médico")
    sample_questions: list[dict[str, Any]] = []
    for i in range(1, max_questions + 1):
        sample_questions.append(
            {
                "question": f"{i}. ¿Qué aspecto principal del documento de {specialty} es relevante para la práctica clínica en {title}?",
                "gold_answer": "Se recomienda revisar el documento original y resumir la recomendación principal según el contexto clínico."
            }
        )
    return sample_questions


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Escribe la salida final en JSONL, una línea por pregunta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

def display_source_path(file_path: Path) -> str:
    """Devuelve una ruta POSIX relativa al repo cuando sea posible."""
    try:
        return file_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return file_path.resolve().as_posix()


def build_question_record(row, file_path, question, question_counter):

    source_title = normalize_text(
        row.get("title") or file_path.stem
    )

    return {
        "question_id": f"q-{question_counter:05d}",
        "question": normalize_text(
            question.get("question", "")
        ),
        "gold_answer": normalize_text(
            question.get("gold_answer", "")
        ),
        "specialty": row.get("specialty", "unknown"),
        "source_title": source_title,
        "document_type": row.get("document_type", "unknown"),
        "source_path": display_source_path(file_path),
    }

def distribute_questions(
    has_markdown: bool,
    has_json: bool,
    max_questions: int,
    selected_format: str = "both",
) -> dict[str, int]:

    if selected_format == "json":
        return {
            "markdown": 0,
            "json": max_questions if has_json else 0,
        }

    if selected_format == "markdown":
        return {
            "markdown": max_questions if has_markdown else 0,
            "json": 0,
        }

    if has_markdown and has_json:
        md_questions = max_questions // 2

        return {
            "markdown": md_questions,
            "json": max_questions - md_questions,
        }

    if has_json:
        return {
            "markdown": 0,
            "json": max_questions,
        }

    if has_markdown:
        return {
            "markdown": max_questions,
            "json": 0,
        }

    raise ValueError("El documento no tiene ningún formato disponible.")

def group_document_pairs(
    selected_docs: list[dict[str, Any]],
    raw_dir: Path,
) -> list[dict[str, Any]]:
    """Agrupa las versiones Markdown y JSON de cada documento."""

    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    raw_dir = raw_dir.resolve()

    for row in selected_docs:

        file_path = row["file_path"]

        relative = file_path.relative_to(raw_dir)

        fmt = relative.parts[0]
        specialty = relative.parts[1]

        if fmt not in ("markdown", "json"):
            continue

        relative_name = Path(*relative.parts[2:]).with_suffix("")
        document_id = row.get("document_id") or relative_name.as_posix()

        key = (specialty, document_id)

        if key not in pairs:
            pairs[key] = {
                "document_id": document_id,
                "specialty": specialty,
                "document_type": row.get("document_type", ""),
                "title": row.get("title", ""),
                "questions_target": row["questions_target"],
                "relative_name": relative_name,
                "paths": {},
            }

        pairs[key]["paths"][fmt] = file_path

    # Buscar automáticamente la representación que falte
    for pair in pairs.values():

        for fmt, extensions in {
            "markdown": [".md", ".markdown"],
            "json": [".json"],
        }.items():

            if fmt in pair["paths"]:
                continue

            for extension in extensions:
                candidate = (
                    raw_dir
                    / fmt
                    / pair["specialty"]
                    / f"{pair['relative_name']}{extension}"
                )

                if candidate.is_file():
                    pair["paths"][fmt] = candidate
                    break

    return list(pairs.values())


def prepare_output_path(output: Path | None, dry_run: bool) -> Path:
    """Reserva una ruta de salida diferenciada y comprueba sobrescrituras."""
    if output is not None:
        if output.exists() or output.is_symlink():
            raise ValueError(f"La salida ya existe: {output}")
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    output_dir = DEFAULT_OUTPUT.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "dry-run" if dry_run else "real"
    run_dir = Path(mkdtemp(prefix=f"csv-{mode}-", dir=output_dir))
    return run_dir / DEFAULT_OUTPUT.name


def main() -> None:
    """Punto de entrada principal del generador de preguntas."""
    parser = argparse.ArgumentParser(description="Genera preguntas desde documentos médicos seleccionados.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Raíz del corpus con las carpetas json y markdown.")
    parser.add_argument(
        "--selected-docs",
        type=Path,
        default=DEFAULT_SELECTED_DOCS,
        help="CSV producido por el selector de documentos.",
    )
    parser.add_argument("--output", type=Path, help="Archivo JSONL de salida con las preguntas generadas.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "both"),
        default="json",
        help="Representación usada para generar preguntas (por defecto: json).",
    )
    parser.add_argument(
        "--max-questions-per-doc",
        type=int,
        help="Límite opcional por documento; por defecto se respeta questions_target.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Modelo del endpoint compatible con OpenAI/Ollama.")
    parser.add_argument("--api-base", type=str, default=DEFAULT_API_BASE, help="Base URL del endpoint LLM. Por defecto usa OPENAI_BASE_URL o la API de OpenAI.")
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY, help="API key para el endpoint. Si no se indica, se usa OPENAI_API_KEY.")
    parser.add_argument("--dry-run", action="store_true", help="Genera preguntas de ejemplo sin llamar al modelo.")
    args = parser.parse_args()
    if args.max_questions_per_doc is not None and args.max_questions_per_doc <= 0:
        parser.error("--max-questions-per-doc debe ser un entero positivo.")

    try:
        selected_docs = load_selected_documents(args.selected_docs, args.raw_dir)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.error(str(exc))

    if not selected_docs:
        parser.error("El CSV de selección no contiene documentos.")

    document_pairs = group_document_pairs(
        selected_docs,
        args.raw_dir,
    )

    if not document_pairs:
        parser.error("No se encontraron documentos válidos.")

    try:
        output_path = prepare_output_path(args.output, args.dry_run)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if not args.dry_run and not args.api_key:
        parser.error(
            "No se encontró una API key. Define OPENAI_API_KEY o OPENAI_KEY "
            "en el entorno o pasa --api-key."
        )

    all_records: list[dict[str, Any]] = []
    processed = 0
    skipped_zero = 0
    requested_total = sum(pair["questions_target"] for pair in document_pairs)
    effective_total = 0
    capped_total = 0

    print(f"\nDocumentos originales encontrados: {len(document_pairs)}")
    print(f"Modo: {'dry-run' if args.dry_run else 'generación real'}")
    print(f"Formato: {args.format}")
    print(f"Modelo: {args.model}")
    print(f"Preguntas objetivo del CSV: {requested_total}")
    if args.max_questions_per_doc is not None:
        print(f"Límite por documento: {args.max_questions_per_doc}")
    print()

    with tqdm(
        document_pairs,
        desc="Generando preguntas",
        unit="doc",
        dynamic_ncols=True
    ) as progress:

        for pair in progress:

            document_id = pair["document_id"]
            specialty = pair["specialty"]
            doc_type = pair["document_type"] or "unknown"

            paths = pair["paths"]
            requested_for_document = pair["questions_target"]
            target_for_document = requested_for_document
            if args.max_questions_per_doc is not None:
                target_for_document = min(
                    requested_for_document,
                    args.max_questions_per_doc,
                )
            capped_total += requested_for_document - target_for_document
            effective_total += target_for_document

            progress.set_postfix_str(document_id[:35])

            if target_for_document == 0:
                skipped_zero += 1
                continue

            if args.format != "both" and args.format not in paths:
                tqdm.write(
                    f"AVISO: {document_id} no tiene formato {args.format}; "
                    f"no se sustituirá por otra representación."
                )

            distribution = distribute_questions(
                has_markdown="markdown" in paths,
                has_json="json" in paths,
                max_questions=target_for_document,
                selected_format=args.format,
            )

            document_processed = False
            records_before_document = len(all_records)

            for fmt, n_questions in distribution.items():

                if n_questions == 0:
                    continue

                file_path = paths[fmt]

                try:
                    doc = read_document(file_path)

                except (
                    OSError,
                    UnicodeError,
                    json.JSONDecodeError,
                    ValueError
                ) as e:
                    tqdm.write(
                        f"ERROR AL LEER: {file_path} -> {e}"
                    )
                    continue

                document_text = build_document_text(doc)

                if not document_text.strip():
                    tqdm.write(
                        f"DOCUMENTO OMITIDO (sin texto): {file_path}"
                    )
                    continue

                raw_metadata = doc.get("metadata")
                metadata = (
                    raw_metadata
                    if isinstance(raw_metadata, dict)
                    else {}
                )

                doc["metadata"] = metadata

                doc["title"] = normalize_text(
                    doc.get("title")
                    or doc.get("medicine_name")
                    or metadata.get("title")
                    or pair["title"]
                    or file_path.stem
                )

                current_doc_type = normalize_text(
                    pair["document_type"]
                    or doc.get("document_type")
                    or metadata.get("document_type")
                    or doc.get("type")
                    or metadata.get("type")
                    or "unknown"
                )

                row = {
                    "title": doc["title"],
                    "specialty": specialty,
                    "document_type": current_doc_type,
                    "format": fmt,
                }

                document_processed = True

                if args.dry_run:

                    generated_questions = build_mock_questions(
                        doc,
                        specialty,
                        current_doc_type,
                        n_questions
                    )

                else:

                    prompt = build_prompt(
                        doc,
                        specialty,
                        current_doc_type,
                        n_questions
                    )

                    generated_questions = call_model(
                        prompt,
                        args.model,
                        args.api_base,
                        args.api_key
                    )

                    tqdm.write(
                        f"{file_path.name} ({fmt}): "
                        f"{len(generated_questions)} preguntas generadas"
                    )

                question_counter = len(all_records) + 1

                for q in generated_questions[:n_questions]:

                    if not isinstance(q, dict):
                        continue

                    record = build_question_record(
                        row,
                        file_path,
                        q,
                        question_counter
                    )

                    if not record["question"] or not record["gold_answer"]:
                        continue

                    record["document_id"] = document_id
                    record["origin_format"] = fmt
                    record["available_formats"] = sorted(paths)

                    all_records.append(record)
                    question_counter += 1

            if document_processed:
                processed += 1

            valid_for_document = len(all_records) - records_before_document
            document_deficit = target_for_document - valid_for_document
            if document_deficit > 0:
                tqdm.write(
                    f"AVISO: {document_id} incorporó {valid_for_document} de "
                    f"{target_for_document} preguntas válidas "
                    f"(déficit: {document_deficit})."
                )

            progress.set_postfix(
                preguntas=len(all_records),
                refresh=True
            )

    write_jsonl(output_path, all_records)
    total_deficit = effective_total - len(all_records)
    print(f"Documentos procesados: {processed}")
    print(f"Documentos omitidos con questions_target=0: {skipped_zero}")
    print(f"Preguntas objetivo efectivas: {effective_total}")
    print(f"Preguntas válidas incorporadas: {len(all_records)}")
    print(f"Déficit total: {total_deficit}")
    if capped_total:
        print(f"Preguntas no intentadas por el límite opcional: {capped_total}")
    print(f"Salida {'dry-run' if args.dry_run else 'real'}: {output_path}")


if __name__ == "__main__":
    main()
