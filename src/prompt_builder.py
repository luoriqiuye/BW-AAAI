from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.io import write_csv_rows


PROMPT_SETTINGS = ("A_frame_only", "B_scene_frame", "C_scene_entity_frame")


def _shorten(text: str, max_words: int = 42) -> str:
    words = str(text or "").replace("\n", " ").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _entity_phrase(entity: dict[str, Any]) -> str:
    parts = [entity.get("color", ""), entity.get("category", "")]
    phrase = " ".join(str(part).strip() for part in parts if str(part).strip())
    relation = str(entity.get("relation", "")).strip()
    return f"{phrase} {relation}".strip()


def _frame_count(clip: dict[str, Any]) -> int:
    count = 0
    for segment in clip.get("segments", []):
        count += len(segment.get("frames", []))
    return count or int(clip.get("frame_count") or 0)


def build_prompt_rows(clips_json: dict[str, Any], setting: str) -> list[dict[str, Any]]:
    if setting not in PROMPT_SETTINGS:
        raise ValueError(f"Unknown prompt setting: {setting}")

    rows: list[dict[str, Any]] = []
    for clip in clips_json.get("clips", []):
        scene = str(clip.get("scene", "")).strip()
        total_frames = _frame_count(clip)
        entity_phrases = [
            _entity_phrase(entity)
            for entity in clip.get("recurring_non_subject_entities", [])
            if _entity_phrase(entity)
        ]
        entity_text = ", ".join(entity_phrases[:5])

        for segment in clip.get("segments", []):
            for frame in segment.get("frames", []):
                frame_desc = str(frame.get("frame_description", "")).strip()
                subject = str(frame.get("main_subject", "")).strip()
                story_beat = str(frame.get("story_beat", "")).strip()
                character_action = str(frame.get("character_action", "")).strip()
                motion_from_previous = str(frame.get("motion_from_previous", "")).strip()
                frame_index = frame.get("frame_index", "")
                frame_label = (
                    f"Frame {frame_index} of {total_frames}"
                    if total_frames
                    else f"Frame {frame_index}"
                )

                story_text = ", ".join(
                    part
                    for part in [
                        frame_label,
                        f"story: {story_beat}" if story_beat else "",
                        f"action: {character_action}" if character_action else "",
                        f"change: {motion_from_previous}"
                        if motion_from_previous
                        else "",
                    ]
                    if part
                )
                fallback_text = frame_desc if not story_beat and not character_action else ""

                if setting == "A_frame_only":
                    prompt = story_text or frame_desc
                elif setting == "B_scene_frame":
                    prompt = ", ".join(
                        part
                        for part in [
                            f"scene: {scene}" if scene else "",
                            story_text or frame_desc,
                        ]
                        if part
                    )
                else:
                    prompt = ", ".join(
                        part
                        for part in [
                            f"scene: {scene}" if scene else "",
                            story_text or frame_desc,
                            f"props: {entity_text}" if entity_text else "",
                            fallback_text,
                        ]
                        if part
                    )

                rows.append(
                    {
                        "clip_id": clip.get("clip_id", ""),
                        "frame_index": frame_index,
                        "prompt_setting": setting,
                        "subject_character": subject,
                        "non_subject_entities": entity_text,
                        "story_beat": story_beat,
                        "character_action": character_action,
                        "motion_from_previous": motion_from_previous,
                        "prompt": _shorten(
                            prompt,
                            max_words=64 if setting == "C_scene_entity_frame" else 60,
                        ),
                    }
                )
    return rows


def write_prompt_outputs(
    clips_json: dict[str, Any],
    output_dir: str | Path,
    settings: tuple[str, ...] = PROMPT_SETTINGS,
) -> dict[str, dict[str, str]]:
    output_root = Path(output_dir)
    written: dict[str, dict[str, str]] = {}

    for setting in settings:
        setting_dir = output_root / setting
        rows = build_prompt_rows(clips_json, setting)
        csv_path = setting_dir / "prompts.csv"
        jsonl_path = setting_dir / "prompts.jsonl"

        write_csv_rows(rows, csv_path)
        setting_dir.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        written[setting] = {
            "csv": csv_path.as_posix(),
            "jsonl": jsonl_path.as_posix(),
        }

    return written
