from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_prompts_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"prompts.csv not found: {path}")

    prompts: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"clip_id", "prompt"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns: clip_id,prompt")
        for row in reader:
            clip_id = (row.get("clip_id") or "").strip()
            prompt = row.get("prompt") or ""
            if clip_id:
                prompts[clip_id] = prompt
    return prompts


def read_frame_prompts_csv(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"frame prompts csv not found: {path}")

    prompts: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"clip_id", "frame_index", "prompt"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns: clip_id,frame_index,prompt")
        for row in reader:
            clip_id = (row.get("clip_id") or "").strip()
            frame_index_raw = (row.get("frame_index") or "").strip()
            prompt = row.get("prompt") or ""
            if not clip_id or not frame_index_raw:
                continue
            frame_index = int(frame_index_raw)
            prompts[(clip_id, frame_index)] = {
                "clip_id": clip_id,
                "frame_index": frame_index,
                "prompt": prompt,
                "subject_character": (row.get("subject_character") or "").strip(),
                "non_subject_entities": (row.get("non_subject_entities") or "").strip(),
            }
    return prompts


def resolve_existing_path(path: Path, fallback: Path | None = None) -> Path:
    if path.exists():
        return path
    if fallback and fallback.exists():
        return fallback
    raise FileNotFoundError(f"Path not found: {path}")
