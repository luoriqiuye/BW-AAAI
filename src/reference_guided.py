from __future__ import annotations

import base64
import csv
import json
import mimetypes
import os
from pathlib import Path
from statistics import mean
from typing import Any


STYLE_PROMPT = (
    "traditional black-and-white Chinese lianhuanhua comic panel, ink line-art, "
    "clear outlines, historical Chinese clothing, no color, no photorealism, "
    "no 3D render, no modern manga style"
)

SCORE_VALUES = [0, 0.5, 1]
OVERALL_WEIGHTS = {
    "reference_consistency_score": 0.50,
    "target_caption_alignment": 0.25,
    "style_consistency": 0.15,
    "event_progression": 0.10,
}


def load_dotenv(dotenv_path: str | Path = ".env") -> None:
    path = Path(dotenv_path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def image_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def openai_client() -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install the openai package to use the OpenAI backend.") from exc

    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required in the environment or .env.")
    return OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)


def read_samples(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("samples"), list):
        return data["samples"]
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unsupported samples JSON format: {path}")


def write_samples(samples: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sample_id(sample: dict[str, Any]) -> str:
    if sample.get("sample_id"):
        return str(sample["sample_id"])
    source_panel = sample.get("source_panel", {})
    target_panel = sample.get("target_panel", {})
    source_panel_id = sample.get("source_panel_id") or source_panel.get("panel_id") or "source"
    target_panel_id = sample.get("target_panel_id") or target_panel.get("panel_id") or "target"
    clip_id = sample.get("clip_id") or "clip"
    return f"{clip_id}__{source_panel_id}_to_{target_panel_id}"


def normalize_sample(sample: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(sample)
    normalized["sample_id"] = sample_id(sample)
    if "source_panel" not in normalized:
        normalized["source_panel"] = {
            "panel_id": normalized.get("source_panel_id", ""),
            "image_path": normalized.get("source_image_path", ""),
            "caption": normalized.get("source_caption", ""),
        }
    if "target_panel" not in normalized:
        normalized["target_panel"] = {
            "panel_id": normalized.get("target_panel_id", ""),
            "caption": normalized.get("target_caption", ""),
        }
    normalized.setdefault("persistent_entities", [])
    normalized.setdefault("new_entities", [])
    normalized.setdefault("retired_entities", [])
    return normalized


def compact_entity_line(entity: dict[str, Any]) -> str:
    attrs = entity.get("source_structural_attributes") or []
    attr_text = ", ".join(str(item) for item in attrs[:4])
    parts = [
        str(entity.get("entity_id", "")).strip(),
        str(entity.get("name", "")).strip(),
        str(entity.get("type", "")).strip(),
        str(entity.get("source_visual_signature", "")).strip(),
        f"attributes: {attr_text}" if attr_text else "",
        f"target role: {entity.get('expected_target_role') or entity.get('target_role')}"
        if entity.get("expected_target_role") or entity.get("target_role")
        else "",
    ]
    return " - ".join(part for part in parts if part)


def build_generation_prompt(sample: dict[str, Any]) -> str:
    source_panel = sample["source_panel"]
    target_panel = sample["target_panel"]
    persistent_lines = [
        compact_entity_line(entity)
        for entity in sample.get("persistent_entities", [])
        if compact_entity_line(entity)
    ]
    new_lines = [
        compact_entity_line(entity)
        for entity in sample.get("new_entities", [])
        if compact_entity_line(entity)
    ]

    persistent_text = "; ".join(persistent_lines[:3])
    new_text = "; ".join(new_lines[:2])
    sections = [
        f"Style: {STYLE_PROMPT}.",
        "Use the source panel as visual reference, but generate the next panel.",
        f"Target caption: {target_panel.get('caption', '')}",
        f"Source context: {source_panel.get('caption', '')}",
    ]
    if persistent_text:
        sections.append(f"Preserve: {persistent_text}.")
    if new_text:
        sections.append(f"Add or emphasize: {new_text}.")
    sections.extend(
        [
            "Do not copy the source composition exactly.",
            "Show clear story progression.",
        ]
    )
    return " ".join(sections)


def score_mean(values: list[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def entity_consistency_score(entity_score: dict[str, Any]) -> float:
    values = [
        float(entity_score.get("presence_consistency", 0)),
        float(entity_score.get("identity_consistency", 0)),
        float(entity_score.get("structural_form_consistency", 0)),
        float(entity_score.get("relation_consistency", 0)),
    ]
    return score_mean(values)


def compute_panel_scores(eval_result: dict[str, Any]) -> dict[str, float]:
    entity_scores = eval_result.get("entity_scores", [])
    for entity_score in entity_scores:
        entity_score["entity_consistency_score"] = entity_consistency_score(entity_score)

    reference_consistency = score_mean(
        [float(item.get("entity_consistency_score", 0)) for item in entity_scores]
    )
    panel_scores = eval_result.setdefault("panel_scores", {})
    panel_scores["reference_consistency_score"] = reference_consistency
    panel_scores.setdefault("target_caption_alignment", 0.0)
    panel_scores.setdefault("style_consistency", 0.0)
    panel_scores.setdefault("event_progression", 0.0)
    panel_scores["overall_score"] = round(
        reference_consistency * OVERALL_WEIGHTS["reference_consistency_score"]
        + float(panel_scores["target_caption_alignment"])
        * OVERALL_WEIGHTS["target_caption_alignment"]
        + float(panel_scores["style_consistency"]) * OVERALL_WEIGHTS["style_consistency"]
        + float(panel_scores["event_progression"]) * OVERALL_WEIGHTS["event_progression"],
        4,
    )
    return panel_scores


def write_csv_rows(rows: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
