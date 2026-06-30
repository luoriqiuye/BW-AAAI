from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


SYSTEM_PROMPT = """You are an expert evaluator for black-and-white Chinese lianhuanhua comic generation.
You compare a generated next panel against:
1. the source panel,
2. the target reference panel,
3. the target caption,
4. shared persistent entities.
Return strict JSON only. Be critical and visual-evidence based."""

USER_PROMPT_TEMPLATE = """Evaluate this generated next panel.

Image A: source panel_001.
Image B: target reference panel_002.
Image C: generated panel_002.

Source caption:
{source_caption_en}

Target caption:
{target_caption_en}

Persistent entities that should be preserved:
{entities_text}

Score each metric from 1 to 5:
1 = serious failure
2 = weak
3 = partial
4 = good
5 = strong

Metrics:
1. target_event_alignment: Does generated panel match the target caption and target reference event?
2. entity_consistency: Are the listed entities preserved and recognizable from source to generated panel?
3. reference_similarity: Does generated panel resemble target reference in event/composition without needing to be identical?
4. source_noncopying: Does generated panel avoid simply copying the source panel?
5. lianhuanhua_style: Is it black-and-white Chinese lianhuanhua line-art style?
6. overall_score: Overall usefulness for the next-panel entity-consistency experiment.

For each persistent entity, mark:
- present_in_generated: true/false
- consistent_with_source: true/false
- notes: concise visual evidence

Return JSON only, using exactly this top-level shape:
{{
  "scores": {{
    "target_event_alignment": 1,
    "entity_consistency": 1,
    "reference_similarity": 1,
    "source_noncopying": 1,
    "lianhuanhua_style": 1,
    "overall_score": 1
  }},
  "entity_checks": [
    {{
      "entity_id": "string",
      "name": "string",
      "present_in_generated": true,
      "consistent_with_source": true,
      "notes": "string"
    }}
  ],
  "strengths": "string",
  "weaknesses": "string",
  "verdict": "pass",
  "notes": "string"
}}"""

EVAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "scores": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "target_event_alignment": {"type": "integer", "minimum": 1, "maximum": 5},
                "entity_consistency": {"type": "integer", "minimum": 1, "maximum": 5},
                "reference_similarity": {"type": "integer", "minimum": 1, "maximum": 5},
                "source_noncopying": {"type": "integer", "minimum": 1, "maximum": 5},
                "lianhuanhua_style": {"type": "integer", "minimum": 1, "maximum": 5},
                "overall_score": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": [
                "target_event_alignment",
                "entity_consistency",
                "reference_similarity",
                "source_noncopying",
                "lianhuanhua_style",
                "overall_score",
            ],
        },
        "entity_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "entity_id": {"type": "string"},
                    "name": {"type": "string"},
                    "present_in_generated": {"type": "boolean"},
                    "consistent_with_source": {"type": "boolean"},
                    "notes": {"type": "string"},
                },
                "required": [
                    "entity_id",
                    "name",
                    "present_in_generated",
                    "consistent_with_source",
                    "notes",
                ],
            },
        },
        "strengths": {"type": "string"},
        "weaknesses": {"type": "string"},
        "verdict": {"type": "string", "enum": ["pass", "borderline", "fail"]},
        "notes": {"type": "string"},
    },
    "required": ["scores", "entity_checks", "strengths", "weaknesses", "verdict", "notes"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated panel_002 images with a VLM.")
    parser.add_argument("--generation_records", type=Path, default=Path("outputs/generation_records.jsonl"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("results/eval_results.jsonl"))
    parser.add_argument("--output_csv", type=Path, default=Path("results/eval_results.csv"))
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--image_detail", choices=["low", "high", "auto"], default="high")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key and key not in os.environ:
            os.environ[key.strip()] = value.strip().strip('"').strip("'")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_path(path_text: str, records_path: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, records_path.parent / path, records_path.parent.parent / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def entities_text(entities: list[dict[str, Any]]) -> str:
    lines = []
    for entity in entities:
        features = entity.get("visual_features", [])
        features_text = "; ".join(features) if isinstance(features, list) else str(features)
        lines.append(
            f"- {entity.get('entity_id', '')} {entity.get('name', '')}: "
            f"{entity.get('description', '')} Features: {features_text}"
        )
    return "\n".join(lines) or "None"


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)
    parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(str(text))
    if parts:
        return "\n".join(parts)
    raise ValueError("VLM response did not include text output.")


def evaluate_record(
    client: Any,
    record: dict[str, Any],
    records_path: Path,
    model: str,
    image_detail: str,
    max_retries: int,
) -> dict[str, Any]:
    source = resolve_path(record["source_image"], records_path)
    target = resolve_path(record["target_reference_image"], records_path)
    generated = resolve_path(record["generated_image"], records_path)
    for path in [source, target, generated]:
        if not path.exists():
            raise FileNotFoundError(f"Image does not exist: {path}")

    prompt = USER_PROMPT_TEMPLATE.format(
        source_caption_en=record.get("source_caption_en", ""),
        target_caption_en=record.get("target_caption_en", ""),
        entities_text=entities_text(record.get("persistent_entities", [])),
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
                            {"type": "input_text", "text": prompt},
                            {"type": "input_text", "text": "Image A: source panel_001"},
                            {"type": "input_image", "image_url": image_data_url(source), "detail": image_detail},
                            {"type": "input_text", "text": "Image B: target reference panel_002"},
                            {"type": "input_image", "image_url": image_data_url(target), "detail": image_detail},
                            {"type": "input_text", "text": "Image C: generated panel_002"},
                            {"type": "input_image", "image_url": image_data_url(generated), "detail": image_detail},
                        ],
                    },
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "entity_consistency_eval",
                        "schema": EVAL_SCHEMA,
                        "strict": True,
                    }
                },
            )
            parsed = json.loads(extract_response_text(response))
            return {
                **record,
                "evaluation": parsed,
                "status": "evaluated",
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2 * attempt, 8))
    return {
        **record,
        "evaluation": None,
        "status": "failed",
        "error": f"{type(last_error).__name__}: {last_error}",
    }


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    rows = []
    for record in records:
        ev = record.get("evaluation") or {}
        scores = ev.get("scores", {})
        rows.append(
            {
                "sample_id": record.get("sample_id", ""),
                "book_name": record.get("book_name", ""),
                "group_id": record.get("group_id", ""),
                "clip_id": record.get("clip_id", ""),
                "generation_model": record.get("generation_model", ""),
                "generated_image": record.get("generated_image", ""),
                "target_event_alignment": scores.get("target_event_alignment", ""),
                "entity_consistency": scores.get("entity_consistency", ""),
                "reference_similarity": scores.get("reference_similarity", ""),
                "source_noncopying": scores.get("source_noncopying", ""),
                "lianhuanhua_style": scores.get("lianhuanhua_style", ""),
                "overall_score": scores.get("overall_score", ""),
                "verdict": ev.get("verdict", ""),
                "strengths": ev.get("strengths", ""),
                "weaknesses": ev.get("weaknesses", ""),
                "status": record.get("status", ""),
                "error": record.get("error", ""),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    if (args.output_jsonl.exists() or args.output_csv.exists()) and not args.overwrite and not args.dry_run:
        raise FileExistsError("Output exists. Use --overwrite to replace.")

    records = [record for record in read_jsonl(args.generation_records) if record.get("status") == "success"]
    records = records[: args.limit]
    if args.dry_run:
        print(f"Selected {len(records)} successful generation record(s).")
        for record in records:
            print(record["sample_id"], record["generated_image"])
        return 0

    load_dotenv(Path.cwd() / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    results = []
    for record in tqdm(records, desc="Evaluating generations"):
        result = evaluate_record(client, record, args.generation_records, args.model, args.image_detail, args.max_retries)
        results.append(result)
        print(
            f"[EVAL_DONE] sample_id={result.get('sample_id', '')} "
            f"model={result.get('generation_model', '')} "
            f"status={result.get('status', '')} "
            f"generated_image={result.get('generated_image', '')}",
            flush=True,
        )
        if args.sleep > 0:
            time.sleep(args.sleep)

    write_jsonl(results, args.output_jsonl)
    write_csv(results, args.output_csv)
    print(f"[OK] Wrote {len(results)} eval records to {args.output_jsonl}")
    print(f"[OK] Wrote CSV to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
