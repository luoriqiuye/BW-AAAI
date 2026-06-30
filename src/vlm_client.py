from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from utils.io import read_json


class VLMClient:
    def describe_image(
        self,
        image_path: str,
        annotation: dict[str, Any] | None = None,
        frame_index: int | None = None,
        frame_count: int | None = None,
        previous_frame_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class MockVLMClient(VLMClient):
    def __init__(self, mock_outputs_path: str | Path = "data/mock_vlm_outputs.json") -> None:
        self.mock_outputs_path = Path(mock_outputs_path)
        self.outputs = read_json(self.mock_outputs_path)

    def describe_image(
        self,
        image_path: str,
        annotation: dict[str, Any] | None = None,
        frame_index: int | None = None,
        frame_count: int | None = None,
        previous_frame_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = Path(image_path)
        lookup_keys = [
            path.as_posix(),
            str(path),
            path.name,
            f"{path.parent.name}/{path.name}",
        ]

        for key in lookup_keys:
            if key in self.outputs:
                return copy.deepcopy(self.outputs[key])

        raise KeyError(
            f"Mock VLM output not found for {image_path}. "
            f"Add an entry to {self.mock_outputs_path} using the absolute path, "
            "relative path, basename, or clip/frame path."
        )


NON_SUBJECT_ENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "frame_id": {"type": "integer"},
        "scene": {"type": "string"},
        "scene_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "main_subject": {"type": "string"},
        "main_subject_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "frame_description": {"type": "string"},
        "frame_description_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "story_beat": {"type": "string"},
        "story_beat_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "character_action": {"type": "string"},
        "character_action_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "motion_from_previous": {"type": "string"},
        "motion_from_previous_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "visible_non_subject_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "category": {"type": "string"},
                    "category_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "color": {"type": "string"},
                    "color_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "material": {"type": "string"},
                    "material_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "shape": {"type": "string"},
                    "shape_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "relation": {"type": "string"},
                    "relation_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "importance": {"type": "string", "enum": ["normal", "high"]},
                },
                "required": [
                    "category",
                    "category_confidence",
                    "color",
                    "color_confidence",
                    "material",
                    "material_confidence",
                    "shape",
                    "shape_confidence",
                    "relation",
                    "relation_confidence",
                    "confidence",
                    "importance",
                ],
            },
        },
    },
    "required": [
        "frame_id",
        "scene",
        "scene_confidence",
        "main_subject",
        "main_subject_confidence",
        "frame_description",
        "frame_description_confidence",
        "story_beat",
        "story_beat_confidence",
        "character_action",
        "character_action_confidence",
        "motion_from_previous",
        "motion_from_previous_confidence",
        "visible_non_subject_entities",
    ],
}


OPENAI_IMAGE_ENTITY_PROMPT = """Analyze this animation frame for prompt generation.

Return only structured data matching the schema.

Definitions:
- The main_subject is the dominant character, person, animal, or object that the frame is about.
- visible_non_subject_entities are visible entities that are not the main subject but may help preserve continuity across generated frames.
- Prefer stable, concrete entities such as furniture, props, containers, tools, signs, doors, windows, clothing accessories, or notable background objects.
- Exclude the main subject, body parts of the main subject, vague background textures, lighting, shadows, camera artifacts, subtitles, watermarks, and tiny unreadable clutter.
- If an entity may recur across frames or is narratively important, mark importance as high; otherwise normal.
- Use short English noun phrases. Use empty strings for unknown color, material, shape, or relation.
- Keep frame_description concise and include the main subject plus important non-subject entities.
- story_beat should describe what is happening in this frame as a beat in a short sequence.
- character_action should describe the main visible pose, gesture, facial reaction, or interaction.
- motion_from_previous should describe what changed from the previous frame. If this is the first frame, write "opening frame".
- Favor story/action continuity over repeating a static room description.
"""

OPENAI_SEQUENCE_CONTEXT_PROMPT = """Sequence context:
- This is frame {frame_index} of {frame_count}.
- Use the previous frame summary to infer story progression and visible change.
- Keep the stable setting and recurring props consistent, but make the current action distinct.
Previous frame summary:
{previous_summary}
"""

OPENAI_ANNOTATION_PROMPT = """The following annotation JSON belongs to this image.
Use it as a hint for visible object categories, object continuity IDs, and bounding boxes.
Do not blindly copy labels if the image contradicts them. Translate romanized or dataset-specific
labels into natural English categories when possible.
"""


def _image_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    output_parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                output_parts.append(str(text))
    if output_parts:
        return "\n".join(output_parts)

    raise ValueError("OpenAI response did not include text output.")


def _coerce_frame_result(result: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(result)
    coerced.setdefault("story_beat", coerced.get("frame_description", ""))
    coerced.setdefault("story_beat_confidence", coerced.get("frame_description_confidence", 0.0))
    coerced.setdefault("character_action", coerced.get("main_subject", ""))
    coerced.setdefault("character_action_confidence", coerced.get("main_subject_confidence", 0.0))
    coerced.setdefault("motion_from_previous", "")
    coerced.setdefault("motion_from_previous_confidence", 0.0)
    coerced["visible_non_subject_entities"] = [
        dict(entity) for entity in coerced.get("visible_non_subject_entities", [])
    ]
    return coerced


def _annotation_summary(annotation: dict[str, Any], max_objects: int = 30) -> dict[str, Any]:
    objects = []
    for item in annotation.get("objects", [])[:max_objects]:
        objects.append(
            {
                "object_id": item.get("object_id", ""),
                "category": item.get("category", ""),
                "raw_category": item.get("raw_category", ""),
                "bbox": item.get("bbox", []),
                "attributes": item.get("attributes", {}),
                "visibility": item.get("visibility"),
            }
        )

    if objects:
        return {
            "image_id": annotation.get("image_id", ""),
            "image_path": annotation.get("image_path", ""),
            "width": annotation.get("width"),
            "height": annotation.get("height"),
            "objects": objects,
        }

    shapes = []
    for index, item in enumerate(annotation.get("shapes", [])[:max_objects], start=1):
        points = item.get("points") or []
        xs = [point[0] for point in points if len(point) >= 2]
        ys = [point[1] for point in points if len(point) >= 2]
        bbox = [min(xs), min(ys), max(xs), max(ys)] if xs and ys else []
        shapes.append(
            {
                "object_id": item.get("group_id") or f"shape_{index:03d}",
                "category": item.get("label", ""),
                "raw_category": item.get("label", ""),
                "bbox": bbox,
                "attributes": item.get("flags", {}),
                "visibility": None,
            }
        )

    return {
        "image_id": annotation.get("imagePath", ""),
        "image_path": annotation.get("imagePath", ""),
        "width": annotation.get("imageWidth"),
        "height": annotation.get("imageHeight"),
        "objects": shapes,
    }


def _load_dotenv(dotenv_path: str | Path = ".env") -> None:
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


class OpenAIVLMClient(VLMClient):
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        image_detail: str = "high",
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI backend requires the openai package. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        _load_dotenv()
        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "OpenAI backend requires an API key. Set OPENAI_API_KEY in your "
                "environment or in a local .env file."
            )

        self.model = model
        self.image_detail = image_detail
        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
        )

    def describe_image(
        self,
        image_path: str,
        annotation: dict[str, Any] | None = None,
        frame_index: int | None = None,
        frame_count: int | None = None,
        previous_frame_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": OPENAI_IMAGE_ENTITY_PROMPT},
        ]
        if frame_index is not None or frame_count is not None or previous_frame_result:
            previous_summary = "none"
            if previous_frame_result:
                previous_summary = json.dumps(
                    {
                        "frame_id": previous_frame_result.get("frame_id"),
                        "story_beat": previous_frame_result.get("story_beat", ""),
                        "character_action": previous_frame_result.get("character_action", ""),
                        "frame_description": previous_frame_result.get("frame_description", ""),
                        "main_subject": previous_frame_result.get("main_subject", ""),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            content.append(
                {
                    "type": "text",
                    "text": OPENAI_SEQUENCE_CONTEXT_PROMPT.format(
                        frame_index=frame_index or "unknown",
                        frame_count=frame_count or "unknown",
                        previous_summary=previous_summary,
                    ),
                }
            )
        if annotation:
            content.append(
                {
                    "type": "text",
                    "text": (
                        OPENAI_ANNOTATION_PROMPT
                        + "\n"
                        + json.dumps(
                            _annotation_summary(annotation),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    ),
                }
            )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(image_path),
                    "detail": self.image_detail,
                },
            }
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": content,
                }
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "non_subject_entity_frame",
                    "schema": NON_SUBJECT_ENTITY_SCHEMA,
                    "strict": True,
                }
            },
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("OpenAI response did not include message content.")
        return _coerce_frame_result(json.loads(content))


def create_vlm_client(
    backend: str,
    mock_outputs_path: str | Path = "data/mock_vlm_outputs.json",
    model: str = "gpt-4o",
    image_detail: str = "high",
) -> VLMClient:
    if backend == "mock":
        return MockVLMClient(mock_outputs_path)
    if backend == "openai":
        return OpenAIVLMClient(model=model, image_detail=image_detail)
    raise ValueError(
        f"Unsupported VLM backend: {backend}. Implemented backends: mock, openai"
    )
