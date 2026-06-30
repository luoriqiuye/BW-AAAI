from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any


CATEGORY_ALIASES = {
    "mug": "cup",
    "coffee cup": "cup",
    "teacup": "cup",
    "school bag": "backpack",
    "bagpack": "backpack",
    "sofa couch": "sofa",
    "couch": "sofa",
    "coffee-table": "coffee table",
    "desk table": "table",
}

COLOR_ALIASES = {
    "light blue": "blue",
    "dark blue": "blue",
    "navy": "blue",
    "scarlet": "red",
    "crimson": "red",
    "burgundy": "red",
    "dark red": "red",
    "light red": "red",
    "grey": "gray",
    "silver": "gray",
}


def _norm_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_category(category: str) -> str:
    normalized = _norm_text(category)
    return CATEGORY_ALIASES.get(normalized, normalized)


def _normalize_color(color: str) -> str:
    normalized = _norm_text(color)
    return COLOR_ALIASES.get(normalized, normalized)


def _relation_tokens(relation: str) -> set[str]:
    stopwords = {"a", "an", "the", "of", "near", "next", "to"}
    return {
        token
        for token in re.findall(r"[a-z0-9]+", _norm_text(relation))
        if token not in stopwords
    }


def _entities_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if normalize_category(left.get("category", "")) != normalize_category(
        right.get("category", "")
    ):
        return False

    left_color = _normalize_color(left.get("color", ""))
    right_color = _normalize_color(right.get("color", ""))
    if left_color and right_color and left_color != right_color:
        return False

    left_relation = _relation_tokens(left.get("relation", ""))
    right_relation = _relation_tokens(right.get("relation", ""))
    if left_relation and right_relation and left_relation.isdisjoint(right_relation):
        return False

    return True


def _most_common(values: list[str]) -> str:
    clean_values = [value for value in values if value]
    if not clean_values:
        return ""
    return Counter(clean_values).most_common(1)[0][0]


def merge_entities_across_frames(
    frame_results: list[dict[str, Any]],
    min_frames: int = 2,
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []

    for frame in frame_results:
        frame_index = int(frame.get("frame_id") or frame.get("frame_index") or 0)
        for raw_entity in frame.get("visible_non_subject_entities", []):
            entity = dict(raw_entity)
            entity["normalized_category"] = normalize_category(entity.get("category", ""))
            entity["normalized_color"] = _normalize_color(entity.get("color", ""))
            entity["frame_index"] = frame_index

            matched_cluster = None
            for cluster in clusters:
                if _entities_match(cluster["prototype"], entity):
                    matched_cluster = cluster
                    break

            if matched_cluster is None:
                clusters.append({"prototype": entity, "mentions": [entity]})
            else:
                matched_cluster["mentions"].append(entity)

    merged: list[dict[str, Any]] = []
    for cluster in clusters:
        mentions = cluster["mentions"]
        frame_indices = sorted({int(mention["frame_index"]) for mention in mentions})
        importance_values = [_norm_text(mention.get("importance", "")) for mention in mentions]
        is_high_importance = "high" in importance_values
        if len(frame_indices) < min_frames and not is_high_importance:
            continue

        confidences = [
            float(mention.get("confidence", 0.0))
            for mention in mentions
            if mention.get("confidence") is not None
        ]
        merged.append(
            {
                "category": _most_common(
                    [normalize_category(mention.get("category", "")) for mention in mentions]
                ),
                "color": _most_common(
                    [_normalize_color(mention.get("color", "")) for mention in mentions]
                ),
                "material": _most_common(
                    [_norm_text(mention.get("material", "")) for mention in mentions]
                ),
                "shape": _most_common(
                    [_norm_text(mention.get("shape", "")) for mention in mentions]
                ),
                "relation": _most_common(
                    [_norm_text(mention.get("relation", "")) for mention in mentions]
                ),
                "confidence": round(sum(confidences) / len(confidences), 3)
                if confidences
                else 0.0,
                "frame_indices": frame_indices,
                "mention_count": len(mentions),
                "importance": "high" if is_high_importance else "normal",
                "mentions": mentions,
            }
        )

    return merged


def assign_entity_ids(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counters: dict[str, int] = defaultdict(int)
    assigned: list[dict[str, Any]] = []

    for entity in sorted(entities, key=lambda item: (item["category"], item["frame_indices"])):
        category = normalize_category(entity.get("category", "")) or "entity"
        slug = re.sub(r"[^a-z0-9]+", "_", category).strip("_") or "entity"
        counters[slug] += 1
        entity_with_id = dict(entity)
        entity_with_id["entity_id"] = f"{slug}_{counters[slug]:02d}"
        assigned.append(entity_with_id)

    return assigned


def _entity_phrase(entity: dict[str, Any]) -> str:
    parts = [
        entity.get("color", ""),
        entity.get("material", ""),
        entity.get("shape", ""),
        entity.get("category", ""),
    ]
    phrase = " ".join(str(part).strip() for part in parts if str(part).strip())
    relation = str(entity.get("relation", "")).strip()
    return f"{phrase} {relation}".strip()


def build_clip_json(
    clip_id: str,
    frame_results: list[dict[str, Any]],
    recurring_entities: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    recurring_entities = recurring_entities or assign_entity_ids(
        merge_entities_across_frames(frame_results)
    )

    frames: list[dict[str, Any]] = []
    for frame in sorted(
        frame_results, key=lambda item: int(item.get("frame_id") or item.get("frame_index") or 0)
    ):
        frame_index = int(frame.get("frame_id") or frame.get("frame_index") or 0)
        frames.append(
            {
                "clip_id": clip_id,
                "frame_index": frame_index,
                "scene": frame.get("scene", ""),
                "main_subject": frame.get("main_subject", ""),
                "frame_description": frame.get("frame_description", ""),
                "story_beat": frame.get("story_beat", ""),
                "character_action": frame.get("character_action", ""),
                "motion_from_previous": frame.get("motion_from_previous", ""),
                "recurring_entity_ids": [
                    entity["entity_id"]
                    for entity in recurring_entities
                    if frame_index in entity.get("frame_indices", [])
                ],
                "non_subject_entities": "|".join(_entity_phrase(entity) for entity in recurring_entities),
            }
        )

    return {
        "clip_id": clip_id,
        "frame_count": len(frames),
        "scene": _most_common([str(frame.get("scene", "")) for frame in frame_results]),
        "recurring_non_subject_entities": recurring_entities,
        "segments": [
            {
                "start_frame_index": frames[0]["frame_index"] if frames else 0,
                "end_frame_index": frames[-1]["frame_index"] if frames else 0,
                "frames": frames,
            }
        ],
    }
