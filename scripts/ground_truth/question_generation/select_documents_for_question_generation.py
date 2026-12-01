
"""Selecciona un subconjunto reproducible de documentos JSON para generar preguntas.

Propósito del script:
- recorrer la carpeta de documentos fuente en data/raw/json;
- obtener la especialidad de la subcarpeta que contiene cada JSON;
- detectar el tipo de documento de cada JSON;
- tomar una muestra aleatoria reproducible con una semilla fija;
- equilibrar la selección por especialidad y, si procede, por tipo documental.

La salida por defecto se guarda dentro de
data/ground_truth/generated/selection/ porque ese espacio es versionable y
comparte mejor con el equipo que la carpeta output/, que suele estar en .gitignore.

Ejemplo de uso:
    python scripts/ground_truth/question_generation/select_documents_for_question_generation.py --docs-per-specialty 5 --question-total 200 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]


def safe_console_text(value: Any) -> str:
    """Convierte a texto ASCII seguro para no romper la consola en Windows."""
    text = str(value)
    return text.encode("ascii", "ignore").decode("ascii")


def infer_document_type(doc: dict[str, Any]) -> str:
    """Clasifica el documento en un tipo general para balancear la muestra."""
    doc_type = str(doc.get("document_type") or "").strip().lower()
    if doc_type in {"guideline", "clinical_guideline"}:
        return "guideline"
    if doc_type in {"technical_sheet", "ficha_tecnica", "medicine", "pharmaceutical_product"}:
        return "ficha_tecnica"
    if doc_type in {"paper", "article", "review", "narrative_review", "systematic_review", "meta_analysis", "rct", "cohort", "case_series", "other"}:
        return "paper"

    if any(key in doc for key in ("medicine_name", "pharmaceutical_form", "posology", "indications")):
        return "ficha_tecnica"

    if any(key in doc for key in ("article_type", "medical_specialty", "author", "journal")):
        return "paper"

    if any(key in doc for key in ("recommendations", "guideline_recommendations", "document_sections")):
        return "guideline"

    return "paper"


def allocate_doc_type_counts(doc_type_counts: dict[str, int], target_count: int) -> dict[str, int]:
    """Distribuye el número deseado de documentos por tipo documental."""
    doc_types = sorted(doc_type_counts)
    if target_count <= 0 or not doc_types:
        return {doc_type: 0 for doc_type in doc_types}

    if len(doc_types) == 1:
        only_type = doc_types[0]
        return {only_type: min(target_count, doc_type_counts[only_type])}

    base = target_count // len(doc_types)
    remainder = target_count % len(doc_types)
    counts = {doc_type: 0 for doc_type in doc_types}

    for idx, doc_type in enumerate(doc_types):
        desired = base + (1 if idx < remainder else 0)
        counts[doc_type] = min(desired, doc_type_counts[doc_type])

    total_assigned = sum(counts.values())
    if total_assigned < target_count:
        remaining = target_count - total_assigned
        order = sorted(doc_types, key=lambda item: (doc_type_counts[item] - counts[item], item), reverse=True)
        while remaining > 0:
            for doc_type in order:
                if remaining <= 0:
                    break
                if counts[doc_type] < doc_type_counts[doc_type]:
                    counts[doc_type] += 1
                    remaining -= 1
    return counts


def pick_documents_for_bucket(items: list[dict[str, Any]], target_count: int, rng: random.Random, balance_document_types: bool) -> list[dict[str, Any]]:
    """Selecciona documentos desde un bucket: aleatorio o equilibrado por tipo."""
    if target_count <= 0:
        return []

    if target_count >= len(items):
        return list(items)

    if balance_document_types:
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_type[str(item.get("document_type") or "unknown")].append(item)

        doc_type_counts = {doc_type: len(group) for doc_type, group in by_type.items()}
        assigned_by_type = allocate_doc_type_counts(doc_type_counts, target_count)

        selected: list[dict[str, Any]] = []
        for doc_type, count in assigned_by_type.items():
            if count <= 0:
                continue
            sample = rng.sample(by_type.get(doc_type, []), min(count, len(by_type.get(doc_type, []))))
            selected.extend(sample)
        if len(selected) < target_count:
            remaining = [item for item in items if item not in selected]
            selected = selected + rng.sample(remaining, min(target_count - len(selected), len(remaining)))
        return selected

    return rng.sample(items, target_count)


def extract_title(doc: dict[str, Any], fallback: str) -> str:
    """Extrae el título del documento si está disponible."""
    if isinstance(doc.get("metadata"), dict):
        title = doc["metadata"].get("title")
        if title:
            return str(title)
    if doc.get("title"):
        return str(doc["title"])
    return fallback


def discover_documents(root_dir: Path) -> list[dict[str, Any]]:
    """Lee los JSON y toma la especialidad de su subcarpeta inmediata."""
    docs: list[dict[str, Any]] = []
    root_dir = root_dir.resolve()

    if not root_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta de entrada: {root_dir}")

    try:
        root_dir.relative_to(REPO_ROOT)
    except ValueError as error:
        raise ValueError(
            f"La carpeta de entrada debe estar dentro del repositorio: {root_dir}"
        ) from error

    specialty_dirs = sorted(
        path for path in root_dir.iterdir() if path.is_dir()
    )

    for specialty_dir in specialty_dirs:
        specialty = specialty_dir.name

        for json_path in sorted(specialty_dir.glob("*.json")):
            try:
                with json_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as error:
                warnings.warn(
                    f"Se omite el JSON inválido o inaccesible {json_path}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            if not isinstance(payload, dict):
                warnings.warn(
                    f"Se omite el JSON {json_path}: la raíz debe ser un objeto.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            docs.append(
                {
                    "file_path": json_path,
                    "relative_path": json_path.relative_to(REPO_ROOT).as_posix(),
                    "specialty": specialty,
                    "title": extract_title(payload, json_path.stem),
                    "document_type": infer_document_type(payload),
                    "raw_document_type": str(payload.get("document_type") or "unknown"),
                    "content": payload,
                }
            )

    return docs


def build_selection(
    documents: list[dict[str, Any]],
    docs_per_specialty: int,
    seed: int,
    balance_document_types: bool = True,
) -> list[dict[str, Any]]:
    """Agrupa por especialidad y escoge la muestra final con una semilla reproducible."""
    by_specialty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in documents:
        by_specialty[doc["specialty"]].append(doc)

    selected: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for specialty in sorted(by_specialty):
        items = by_specialty[specialty]
        allowed = min(docs_per_specialty, len(items))
        if allowed <= 0:
            continue
        chosen = pick_documents_for_bucket(items, allowed, rng, balance_document_types=balance_document_types)
        selected.extend(chosen)

    return sorted(
        selected,
        key=lambda item: (item["specialty"], str(item["relative_path"])),
    )


def write_csv(output_path: Path, selected: list[dict[str, Any]], total_questions: int, seed: int) -> None:
    """Escribe la lista final de documentos elegidos para la generación de preguntas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "selection_order",
        "specialty",
        "title",
        "document_type",
        "relative_path",
        "questions_target",
        "seed",
    ]

    docs_count = len(selected)
    base = total_questions // docs_count if docs_count else 0
    remainder = total_questions % docs_count if docs_count else 0

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i, doc in enumerate(selected, start=1):
            questions_target = base + (1 if i <= remainder else 0)
            doc["seed"] = seed
            writer.writerow(
                {
                    "selection_order": i,
                    "specialty": doc["specialty"],
                    "title": doc["title"],
                    "document_type": doc["document_type"],
                    "relative_path": str(doc["relative_path"]),
                    "questions_target": questions_target,
                    "seed": seed,
                }
            )


def write_manifest(output_path: Path, docs_per_specialty: int, seed: int, total_questions: int, selected: list[dict[str, Any]]) -> None:
    """Guarda una vista resumida de la muestra con las cantidades por especialidad."""
    specialties: dict[str, int] = defaultdict(int)
    for doc in selected:
        specialties[doc["specialty"]] += 1

    manifest = {
        "selection_strategy": "equal_per_specialty_random_sample",
        "seed": seed,
        "docs_per_specialty_requested": docs_per_specialty,
        "selected_documents_count": len(selected),
        "question_total_target": total_questions,
        "questions_per_document_target": round(total_questions / len(selected)) if selected else 0,
        "specialties_selected": dict(sorted(specialties.items())),
        "documents": [
            {
                "specialty": doc["specialty"],
                "title": doc["title"],
                "document_type": doc["document_type"],
                "relative_path": str(doc["relative_path"]),
            }
            for doc in selected
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    """Parámetros de ejecución del script."""
    parser = argparse.ArgumentParser(description="Selecciona documentos aleatorios equilibrando por especialidad y tipo documental.")
    parser.add_argument("--input-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "json", help="Carpeta con los JSON fuente.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "ground_truth" / "generated" / "selection", help="Carpeta para guardar los resultados.")
    parser.add_argument("--docs-per-specialty", type=int, default=5, help="Documentos a tomar por especialidad, si existen suficientes.")
    parser.add_argument("--question-total", type=int, default=200, help="Número total de preguntas a generar sobre la muestra final.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para la reproducción del muestreo aleatorio.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permite sobrescribir el CSV y el manifiesto si ya existen.",
    )
    parser.add_argument(
        "--balance-document-types",
        action="store_true",
        default=True,
        help="Equilibra también el número de guideline, paper y ficha técnica dentro de cada especialidad cuando sea posible.",
    )
    parser.add_argument(
        "--no-balance-document-types",
        dest="balance_document_types",
        action="store_false",
        help="Desactiva el equilibrio por tipo documental.",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada principal del selector."""
    args = parse_args()

    if args.docs_per_specialty <= 0:
        raise ValueError("--docs-per-specialty debe ser un entero positivo.")
    if args.question_total <= 0:
        raise ValueError("--question-total debe ser un entero positivo.")

    csv_path = args.output_dir / "selected_documents.csv"
    manifest_path = args.output_dir / "selection_manifest.json"
    existing_outputs = [path for path in (csv_path, manifest_path) if path.exists()]
    if existing_outputs and not args.overwrite:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Ya existen archivos de salida: {paths}. Usa --overwrite para reemplazarlos."
        )

    documents = discover_documents(args.input_dir)
    if not documents:
        raise FileNotFoundError(f"No encontramos documentos JSON válidos en {args.input_dir}")

    selected = build_selection(
        documents,
        args.docs_per_specialty,
        args.seed,
        balance_document_types=args.balance_document_types,
    )
    if not selected:
        raise RuntimeError("La selección final está vacía.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(csv_path, selected, args.question_total, args.seed)
    write_manifest(manifest_path, args.docs_per_specialty, args.seed, args.question_total, selected)

    print(f"Documentos encontrados: {len(documents)}")
    print(f"Especialidades detectadas: {len({d['specialty'] for d in documents})}")
    print(f"Especialidades usadas: {len({d['specialty'] for d in selected})}")
    print(f"Documentos seleccionados: {len(selected)}")
    print(f"Documentos por especialidad: {args.docs_per_specialty}")
    print(f"Preguntas objetivo: {args.question_total}")
    print(f"Preguntas aprox. por documento: {round(args.question_total / len(selected))}")
    print(f"CSV: {csv_path}")
    print(f"Manifest: {manifest_path}")

    print("\nListado de selección:")
    for index, doc in enumerate(selected, start=1):
        print(
            f"{index:02d}. [{safe_console_text(doc['specialty'])}] "
            f"{safe_console_text(doc['title'])} -> {safe_console_text(doc['relative_path'])}"
        )


if __name__ == "__main__":
    main()
