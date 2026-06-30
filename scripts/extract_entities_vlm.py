from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import mimetypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm


SYSTEM_PROMPT = """You are an expert annotator for black-and-white Chinese lianhuanhua comic panels.
Your task is to extract shared persistent visual entities that are clearly visible in both sequential panels.
Only extract entities that appear clearly in panel 1 and are also clearly visible in panel 2, so they are suitable for entity-consistency evaluation.
Do not extract entities that appear in only one panel.
Do not extract tiny, ambiguous, heavily occluded, or visually unreliable details.
Do not extract text captions, page borders, or decorative frames.
Use generic names when identities are unclear.
Return valid JSON only."""

USER_PROMPT_TEMPLATE = """You are given two sequential panel images from a two-panel comic clip.

Panel 1 is the source panel.
Panel 2 is the target reference panel.

Source caption:
{source_caption_en}

Target caption for the next panel:
{target_caption_en}

Extract 3 to 5 shared persistent entities that are clearly visible in both panel 1 and panel 2.

For each entity, provide:
1. entity_id
2. name
3. type
4. description
5. visual_features
6. expected_target_role

Guidelines:
1. Prefer clear main characters, supporting characters, crowds, important props, and background landmarks.
2. Only choose entities visible in both panels.
3. Avoid entities that appear only in panel 1 or only in panel 2.
4. Avoid tiny or unclear objects.
4. Avoid page text and panel borders.
5. Use generic descriptions if identity is unclear.
6. Focus on structural and visual features, not color.
7. The output should contain 3 to 5 entities when possible.
8. If only 1 or 2 clear shared entities exist, return the available shared entities and set status to "usable_low_entity_count".
9. If no clear shared entity exists, return an empty list and set status to "needs_review".

Allowed entity types:
main_character, supporting_character, crowd, prop, background_entity, scene_landmark, animal, vehicle, weapon, building, other.

Return JSON only:

{{
  "persistent_entities": [
    {{
      "entity_id": "char_01",
      "name": "...",
      "type": "main_character",
      "description": "...",
      "visual_features": ["...", "..."],
      "expected_target_role": "..."
    }}
  ],
  "status": "ready",
  "notes": ""
}}"""

ENTITY_TYPES = [
    "main_character",
    "supporting_character",
    "crowd",
    "prop",
    "background_entity",
    "scene_landmark",
    "animal",
    "vehicle",
    "weapon",
    "building",
    "other",
]

ENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "persistent_entities": {
            "type": "array",
            "minItems": 0,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "entity_id": {"type": "string"},
                    "name": {"type": "string"},
                    "type": {"type": "string", "enum": ENTITY_TYPES},
                    "description": {"type": "string"},
                    "visual_features": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "expected_target_role": {"type": "string"},
                },
                "required": [
                    "entity_id",
                    "name",
                    "type",
                    "description",
                    "visual_features",
                    "expected_target_role",
                ],
            },
        },
        "status": {"type": "string", "enum": ["ready", "usable_low_entity_count", "needs_review"]},
        "notes": {"type": "string"},
    },
    "required": ["persistent_entities", "status", "notes"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract persistent entities from source comic panels using a VLM."
    )
    parser.add_argument("--input_jsonl", type=Path, default=Path("metadata/input_pairs.jsonl"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("metadata/entity_metadata.jsonl"))
    parser.add_argument("--output_csv", type=Path, default=Path("metadata/entity_metadata.csv"))
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max_side", type=int, default=1536)
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--save_raw", action="store_true")
    return parser.parse_args()


def load_dotenv(dotenv_path: Path = Path(".env")) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(record: dict[str, Any], path: Path) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def sample_number(record: dict[str, Any]) -> int:
    sample_id = str(record.get("sample_id", ""))
    try:
        return int(sample_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def existing_sample_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {record.get("sample_id", "") for record in read_jsonl(path)}


def resolve_image_path(path_text: str, input_jsonl: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path

    candidates = [
        Path.cwd() / path,
        input_jsonl.parent.parent / path,
        input_jsonl.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def relative_path(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def image_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def compressed_image_data_url(image_path: Path, max_side: int, jpeg_quality: int) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def verify_image_readable(image_path: Path) -> None:
    with Image.open(image_path) as image:
        image.verify()


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(str(text))
    if parts:
        return "\n".join(parts)

    raise ValueError("VLM response did not include text output.")


def normalize_entity(entity: dict[str, Any]) -> dict[str, Any]:
    visual_features = entity.get("visual_features", [])
    if not isinstance(visual_features, list):
        visual_features = [str(visual_features)]
    return {
        "entity_id": str(entity.get("entity_id", "")).strip(),
        "name": str(entity.get("name", "")).strip(),
        "type": str(entity.get("type", "other")).strip(),
        "description": str(entity.get("description", "")).strip(),
        "visual_features": [str(item).strip() for item in visual_features if str(item).strip()],
        "expected_target_role": str(entity.get("expected_target_role", "")).strip(),
    }


def assign_stable_entity_ids(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prefixes = {
        "main_character": "char",
        "supporting_character": "supp",
        "crowd": "grp",
        "prop": "obj",
        "background_entity": "bg",
        "scene_landmark": "bg",
        "animal": "animal",
        "vehicle": "vehicle",
        "weapon": "weapon",
        "building": "building",
        "other": "obj",
    }
    counts: dict[str, int] = {}
    normalized: list[dict[str, Any]] = []
    for entity in entities:
        entity_type = entity["type"] if entity["type"] in ENTITY_TYPES else "other"
        prefix = prefixes[entity_type]
        counts[prefix] = counts.get(prefix, 0) + 1
        fixed = dict(entity)
        fixed["type"] = entity_type
        fixed["entity_id"] = f"{prefix}_{counts[prefix]:02d}"
        normalized.append(fixed)
    return normalized


def parse_entity_json(text: str) -> tuple[list[dict[str, Any]], str, str]:
    data = json.loads(text)
    entities = [normalize_entity(entity) for entity in data.get("persistent_entities", [])]
    entities = [entity for entity in entities if entity["entity_id"] and entity["name"]]
    entities = assign_stable_entity_ids(entities)
    status = str(data.get("status", "ready")).strip() or "ready"
    notes = str(data.get("notes", "")).strip()
    if len(entities) == 0:
        status = "needs_review"
        notes = notes or "No clear shared persistent entities were extracted."
    elif len(entities) < 3:
        status = "usable_low_entity_count"
        notes = notes or "Only 1-2 clear shared persistent entities were extracted."
    else:
        status = "ready"
    return entities, status, notes


def extract_entities(
    client: Any,
    model: str,
    image_path: Path,
    target_image_path: Path,
    source_caption_en: str,
    target_caption_en: str,
    max_retries: int,
    save_raw: bool,
    raw_output_path: Path | None,
    max_side: int,
    jpeg_quality: int,
) -> tuple[list[dict[str, Any]], str, str]:
    verify_image_readable(image_path)
    verify_image_readable(target_image_path)
    data_url = compressed_image_data_url(image_path, max_side, jpeg_quality)
    target_data_url = compressed_image_data_url(target_image_path, max_side, jpeg_quality)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        source_caption_en=source_caption_en,
        target_caption_en=target_caption_en,
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": user_prompt},
                            {"type": "input_text", "text": "Panel 1 source image:"},
                            {"type": "input_image", "image_url": data_url},
                            {"type": "input_text", "text": "Panel 2 target reference image:"},
                            {"type": "input_image", "image_url": target_data_url},
                        ],
                    },
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "persistent_entities",
                        "schema": ENTITY_SCHEMA,
                        "strict": True,
                    }
                },
            )
            response_text = extract_response_text(response)
            if save_raw and raw_output_path is not None:
                raw_output_path.parent.mkdir(parents=True, exist_ok=True)
                with raw_output_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"raw_response": response_text}, ensure_ascii=False) + "\n")
            return parse_entity_json(response_text)
        except Exception as exc:  # noqa: BLE001 - invalid JSON/API errors should retry.
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 8.0))

    detail = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown error"
    raise RuntimeError(f"entity extraction failed after {max_retries} attempts ({detail})") from last_error


def build_failure_record(
    sample: dict[str, Any],
    source_image: str,
    target_image: str,
    note: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample.get("sample_id", ""),
        "book_name": sample.get("book_name", ""),
        "clip_id": sample.get("clip_id", ""),
        "source_image": source_image,
        "target_reference_image": target_image,
        "source_caption_en": sample.get("source_panel", {}).get("caption_en", ""),
        "target_caption_en": sample.get("target_panel", {}).get("caption_en", ""),
        "persistent_entities": [],
        "status": "needs_review",
        "notes": note,
    }


def build_record(
    sample: dict[str, Any],
    source_image: str,
    target_image: str,
    entities: list[dict[str, Any]],
    status: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample.get("sample_id", ""),
        "book_name": sample.get("book_name", ""),
        "clip_id": sample.get("clip_id", ""),
        "source_image": source_image,
        "target_reference_image": target_image,
        "source_caption_en": sample.get("source_panel", {}).get("caption_en", ""),
        "target_caption_en": sample.get("target_panel", {}).get("caption_en", ""),
        "persistent_entities": entities,
        "status": status,
        "notes": notes,
    }


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "sample_id",
        "book_name",
        "clip_id",
        "source_image",
        "target_reference_image",
        "source_caption_en",
        "target_caption_en",
        "entity_id",
        "entity_name",
        "entity_type",
        "description",
        "visual_features",
        "expected_target_role",
        "status",
        "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            entities = record.get("persistent_entities", [])
            if not entities:
                writer.writerow(
                    {
                        "sample_id": record["sample_id"],
                        "book_name": record["book_name"],
                        "clip_id": record["clip_id"],
                        "source_image": record["source_image"],
                        "target_reference_image": record.get("target_reference_image", ""),
                        "source_caption_en": record["source_caption_en"],
                        "target_caption_en": record["target_caption_en"],
                        "entity_id": "",
                        "entity_name": "",
                        "entity_type": "",
                        "description": "",
                        "visual_features": "",
                        "expected_target_role": "",
                        "status": record["status"],
                        "notes": record["notes"],
                    }
                )
                continue
            for entity in entities:
                writer.writerow(
                    {
                        "sample_id": record["sample_id"],
                        "book_name": record["book_name"],
                        "clip_id": record["clip_id"],
                        "source_image": record["source_image"],
                        "target_reference_image": record.get("target_reference_image", ""),
                        "source_caption_en": record["source_caption_en"],
                        "target_caption_en": record["target_caption_en"],
                        "entity_id": entity["entity_id"],
                        "entity_name": entity["name"],
                        "entity_type": entity["type"],
                        "description": entity["description"],
                        "visual_features": "; ".join(entity["visual_features"]),
                        "expected_target_role": entity["expected_target_role"],
                        "status": record["status"],
                        "notes": record["notes"],
                    }
                )


def ensure_outputs_can_be_written(output_jsonl: Path, output_csv: Path, overwrite: bool, resume: bool) -> None:
    if not overwrite and not resume:
        existing = [path for path in [output_jsonl, output_csv] if path.exists()]
        if existing:
            joined = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"Output file(s) already exist: {joined}. Use --overwrite or --resume.")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)


def select_samples(samples: list[dict[str, Any]], limit: int, skip_ids: set[str]) -> list[dict[str, Any]]:
    ready_samples = [sample for sample in samples if sample.get("status") == "ready"]
    selected: list[dict[str, Any]] = []
    for sample in ready_samples:
        if sample.get("sample_id", "") in skip_ids:
            continue
        selected.append(sample)
        if len(selected) >= limit:
            break
    return selected


def process_sample(
    client: Any,
    sample: dict[str, Any],
    input_jsonl: Path,
    model: str,
    max_retries: int,
    save_raw: bool,
    raw_output_path: Path | None,
    max_side: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    image_text = sample.get("source_panel", {}).get("image_path", "")
    target_text = sample.get("target_panel", {}).get("reference_image_path", "")
    image_path = resolve_image_path(image_text, input_jsonl)
    target_image_path = resolve_image_path(target_text, input_jsonl)
    source_image = relative_path(image_path, Path.cwd()) if image_path.exists() else image_text
    target_image = relative_path(target_image_path, Path.cwd()) if target_image_path.exists() else target_text

    if not image_path.exists():
        return build_failure_record(sample, source_image, target_image, "Source image is missing.")
    if not target_image_path.exists():
        return build_failure_record(sample, source_image, target_image, "Target reference image is missing.")

    try:
        entities, status, notes = extract_entities(
            client=client,
            model=model,
            image_path=image_path,
            target_image_path=target_image_path,
            source_caption_en=sample.get("source_panel", {}).get("caption_en", ""),
            target_caption_en=sample.get("target_panel", {}).get("caption_en", ""),
            max_retries=max_retries,
            save_raw=save_raw,
            raw_output_path=raw_output_path,
            max_side=max_side,
            jpeg_quality=jpeg_quality,
        )
        return build_record(sample, source_image, target_image, entities, status, notes)
    except Exception as exc:  # noqa: BLE001 - one failed sample should not stop the full batch.
        note = f"{type(exc).__name__}: {exc}"
        print(f"[WARN] {sample.get('sample_id', '')}: {note}", file=sys.stderr)
        return build_failure_record(sample, source_image, target_image, note)


def main() -> int:
    args = parse_args()
    if args.overwrite and args.resume:
        raise ValueError("Use either --overwrite or --resume, not both.")
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path.cwd().parent / ".env")

    samples = read_jsonl(args.input_jsonl)
    skip_ids = existing_sample_ids(args.output_jsonl) if args.resume else set()
    selected = select_samples(samples, args.limit, skip_ids)

    if args.dry_run:
        print(f"Loaded {len(samples)} input sample(s).")
        print(f"Selected {len(selected)} ready sample(s), limit={args.limit}, skipped_by_resume={len(skip_ids)}.")
        for sample in selected:
            image_text = sample.get("source_panel", {}).get("image_path", "")
            image_path = resolve_image_path(image_text, args.input_jsonl)
            print(f"{sample.get('sample_id')}: {image_text} | exists={image_path.exists()}")
        return 0

    ensure_outputs_can_be_written(args.output_jsonl, args.output_csv, args.overwrite, args.resume)
    if args.overwrite:
        args.output_jsonl.write_text("", encoding="utf-8")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in the environment.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Missing package: openai. Install with: pip install -r requirements.txt") from exc

    existing_records = read_jsonl(args.output_jsonl) if args.resume and args.output_jsonl.exists() else []
    new_records: list[dict[str, Any]] = []
    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    raw_output_path = args.output_jsonl.with_suffix(".raw.jsonl") if args.save_raw else None

    workers = max(1, args.workers)
    if workers == 1:
        for index, sample in enumerate(tqdm(selected, desc="Extracting entities"), 1):
            record = process_sample(
                client,
                sample,
                args.input_jsonl,
                args.model,
                args.max_retries,
                args.save_raw,
                raw_output_path,
                args.max_side,
                args.jpeg_quality,
            )
            new_records.append(record)
            append_jsonl(record, args.output_jsonl)
            if args.sleep > 0 and index < len(selected):
                time.sleep(args.sleep)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    process_sample,
                    client,
                    sample,
                    args.input_jsonl,
                    args.model,
                    args.max_retries,
                    args.save_raw,
                    raw_output_path,
                    args.max_side,
                    args.jpeg_quality,
                )
                for sample in selected
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting entities"):
                record = future.result()
                new_records.append(record)
                append_jsonl(record, args.output_jsonl)

    all_records = existing_records + new_records
    all_records.sort(key=sample_number)
    write_jsonl(all_records, args.output_jsonl)
    write_csv(all_records, args.output_csv)
    print(f"[OK] Wrote {len(all_records)} record(s) to {args.output_jsonl}")
    print(f"[OK] Wrote CSV to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
