from __future__ import annotations

from pathlib import Path
from typing import Any
import re

from src.entity_merger import assign_entity_ids, build_clip_json, merge_entities_across_frames
from src.prompt_builder import write_prompt_outputs
from src.vlm_client import VLMClient
from utils.io import read_json, write_json


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _frame_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    if match:
        return (int(match.group(1)), path.name)
    return (10**9, path.name)


def _with_review_confidences(frame_result: dict[str, Any]) -> dict[str, Any]:
    reviewed = dict(frame_result)
    reviewed["field_confidences"] = {
        "scene": frame_result.get("scene_confidence"),
        "main_subject": frame_result.get("main_subject_confidence"),
        "frame_description": frame_result.get("frame_description_confidence"),
        "story_beat": frame_result.get("story_beat_confidence"),
        "character_action": frame_result.get("character_action_confidence"),
        "motion_from_previous": frame_result.get("motion_from_previous_confidence"),
    }

    reviewed_entities = []
    for entity in frame_result.get("visible_non_subject_entities", []):
        reviewed_entity = dict(entity)

        def entity_field_confidence(field_name: str) -> Any:
            if field_name not in entity:
                return None
            return entity.get(f"{field_name}_confidence", entity.get("confidence"))

        reviewed_entity["field_confidences"] = {
            "category": entity_field_confidence("category"),
            "color": entity_field_confidence("color"),
            "material": entity_field_confidence("material"),
            "shape": entity_field_confidence("shape"),
            "relation": entity_field_confidence("relation"),
        }
        reviewed_entities.append(reviewed_entity)
    reviewed["visible_non_subject_entities"] = reviewed_entities
    return reviewed


def collect_clip_images(image_dir: str | Path) -> dict[str, list[Path]]:
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"Image directory not found: {root}")

    direct_frames = [
        path
        for path in sorted(root.iterdir(), key=_frame_sort_key)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if direct_frames:
        return {root.name: direct_frames}

    clips: dict[str, list[Path]] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        frames = [
            path
            for path in sorted(child.iterdir(), key=_frame_sort_key)
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if frames:
            clips[child.name] = frames
    return clips


def _annotation_path_for_image(
    annotation_dir: str | Path | None,
    clip_id: str,
    image_path: Path,
) -> Path | None:
    candidates: list[Path] = []
    if annotation_dir:
        root = Path(annotation_dir)
        candidates.extend(
            [
                root / f"{clip_id}__{image_path.stem}.json",
                root / f"{image_path.stem}.json",
                root / clip_id / f"{image_path.stem}.json",
            ]
        )
    candidates.append(image_path.with_suffix(".json"))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def describe_image_dir(
    image_dir: str | Path,
    vlm_client: VLMClient,
    annotation_dir: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    clip_images = collect_clip_images(image_dir)
    results: dict[str, list[dict[str, Any]]] = {}

    for clip_id, image_paths in clip_images.items():
        frame_results: list[dict[str, Any]] = []
        frame_count = len(image_paths)
        previous_frame_result: dict[str, Any] | None = None
        for fallback_index, image_path in enumerate(image_paths, start=1):
            annotation_path = _annotation_path_for_image(annotation_dir, clip_id, image_path)
            annotation = read_json(annotation_path) if annotation_path else None
            result = vlm_client.describe_image(
                image_path.as_posix(),
                annotation=annotation,
                frame_index=fallback_index,
                frame_count=frame_count,
                previous_frame_result=previous_frame_result,
            )
            result["frame_id"] = fallback_index
            result["image_path"] = image_path.as_posix()
            if annotation_path:
                result["annotation_path"] = annotation_path.as_posix()
            frame_results.append(result)
            previous_frame_result = result
        results[clip_id] = frame_results

    return results


def build_outputs(
    image_dir: str | Path,
    vlm_client: VLMClient,
    output_path: str | Path,
    review_output_path: str | Path | None = None,
    prompt_output_dir: str | Path | None = None,
    annotation_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame_results_by_clip = describe_image_dir(image_dir, vlm_client, annotation_dir)
    clips: list[dict[str, Any]] = []
    review_clips: list[dict[str, Any]] = []

    for clip_id, frame_results in frame_results_by_clip.items():
        recurring_entities = assign_entity_ids(merge_entities_across_frames(frame_results))
        clips.append(build_clip_json(clip_id, frame_results, recurring_entities))
        review_clips.append(
            {
                "clip_id": clip_id,
                "frame_count": len(frame_results),
                "raw_frame_results": [
                    _with_review_confidences(frame_result)
                    for frame_result in frame_results
                ],
                "recurring_non_subject_entities": recurring_entities,
            }
        )

    auto_json: dict[str, Any] = {
        "source_image_dir": Path(image_dir).as_posix(),
        "source_annotation_dir": Path(annotation_dir).as_posix() if annotation_dir else None,
        "clip_count": len(clips),
        "clips": clips,
    }
    review_json = {
        "source_image_dir": Path(image_dir).as_posix(),
        "source_annotation_dir": Path(annotation_dir).as_posix() if annotation_dir else None,
        "clip_count": len(review_clips),
        "clips": review_clips,
    }

    output = Path(output_path)
    review_output = Path(review_output_path) if review_output_path else output.with_name("clips.review.json")
    prompt_dir = Path(prompt_output_dir) if prompt_output_dir else output.parent / "prompt_settings"

    write_json(auto_json, output)
    write_json(review_json, review_output)
    prompt_outputs = write_prompt_outputs(auto_json, prompt_dir)

    return {
        "clips_auto": output.as_posix(),
        "clips_review": review_output.as_posix(),
        "prompt_outputs": prompt_outputs,
        "clip_count": len(clips),
    }
