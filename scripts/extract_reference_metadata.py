from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reference_guided import (
    build_generation_prompt,
    image_data_url,
    normalize_sample,
    openai_client,
    read_samples,
    write_samples,
)


REFERENCE_METADATA_PROMPT = """You are preparing metadata for a reference-guided next-panel comic generation experiment.

You will receive:
- a source comic panel image
- the source caption
- the target caption for the next panel

Your task is not scoring. Your task is to extract reference metadata from the source image and captions.

Separate entities into three groups:
1. persistent_entities: entities that are visible in the source panel and should continue into the target panel.
2. new_entities: entities or actions expected in the target panel that are not visible in the source panel.
3. retired_entities: source-panel entities that may reasonably disappear in the target panel.

Persistent entities are the core evaluation objects. Do not force every source object to persist.
If a named character is already visible in the source image and also appears in the target caption,
put that character in persistent_entities, not new_entities. A character can be newly named in the
target caption but still be visually persistent if they were already shown in the source panel.
For source-visible characters, prefer persistent when there is any reasonable chance they continue.
Keep entity descriptions useful for black-and-white Chinese lianhuanhua image generation and evaluation.
Use English visual descriptions, but keep Chinese names when helpful.
"""


ENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "entity_id": {"type": "string"},
        "name": {"type": "string"},
        "type": {
            "type": "string",
            "enum": [
                "main_character",
                "supporting_character",
                "character_group",
                "non_subject_entity",
                "background_landmark",
                "prop",
                "action_or_relation",
            ],
        },
        "source_visual_signature": {"type": "string"},
        "source_structural_attributes": {
            "type": "array",
            "items": {"type": "string"},
        },
        "source_position_and_relation": {"type": "string"},
        "expected_in_target": {"type": "boolean"},
        "expected_target_role": {"type": "string"},
    },
    "required": [
        "entity_id",
        "name",
        "type",
        "source_visual_signature",
        "source_structural_attributes",
        "source_position_and_relation",
        "expected_in_target",
        "expected_target_role",
    ],
}


REFERENCE_METADATA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "sample_id": {"type": "string"},
        "clip_id": {"type": "string"},
        "source_panel_id": {"type": "string"},
        "target_panel_id": {"type": "string"},
        "source_caption": {"type": "string"},
        "target_caption": {"type": "string"},
        "persistent_entities": {
            "type": "array",
            "items": ENTITY_SCHEMA,
        },
        "new_entities": {
            "type": "array",
            "items": ENTITY_SCHEMA,
        },
        "retired_entities": {
            "type": "array",
            "items": ENTITY_SCHEMA,
        },
        "metadata_summary": {"type": "string"},
    },
    "required": [
        "sample_id",
        "clip_id",
        "source_panel_id",
        "target_panel_id",
        "source_caption",
        "target_caption",
        "persistent_entities",
        "new_entities",
        "retired_entities",
        "metadata_summary",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract persistent/new/retired reference entities for pair-wise next-panel generation."
    )
    parser.add_argument("--input_json", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--backend", choices=["openai", "mock"], default="openai")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--image_detail", choices=["low", "high", "auto"], default="high")
    return parser.parse_args()


def mock_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    source_panel = sample["source_panel"]
    target_panel = sample["target_panel"]
    return {
        "sample_id": sample["sample_id"],
        "clip_id": str(sample.get("clip_id", "")),
        "source_panel_id": str(source_panel.get("panel_id", "")),
        "target_panel_id": str(target_panel.get("panel_id", "")),
        "source_caption": str(source_panel.get("caption", "")),
        "target_caption": str(target_panel.get("caption", "")),
        "persistent_entities": [
            {
                "entity_id": "char_01",
                "name": "main recurring figure",
                "type": "main_character",
                "source_visual_signature": "mock recurring character from the source panel",
                "source_structural_attributes": ["mock robe", "central figure"],
                "source_position_and_relation": "central source-panel figure",
                "expected_in_target": True,
                "expected_target_role": "continue the target-panel event",
            }
        ],
        "new_entities": [],
        "retired_entities": [],
        "metadata_summary": "Mock metadata for pipeline validation.",
    }


def extract_with_openai(
    sample: dict[str, Any],
    model: str,
    image_detail: str,
) -> dict[str, Any]:
    client = openai_client()
    source_panel = sample["source_panel"]
    target_panel = sample["target_panel"]
    source_image_path = Path(source_panel["image_path"])
    if not source_image_path.exists():
        raise FileNotFoundError(f"Source image not found: {source_image_path}")

    context = {
        "sample_id": sample["sample_id"],
        "clip_id": sample.get("clip_id", ""),
        "source_panel_id": source_panel.get("panel_id", ""),
        "target_panel_id": target_panel.get("panel_id", ""),
        "source_caption": source_panel.get("caption", ""),
        "target_caption": target_panel.get("caption", ""),
    }
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": REFERENCE_METADATA_PROMPT},
                    {
                        "type": "text",
                        "text": "Sample JSON:\n"
                        + json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url(source_image_path),
                            "detail": image_detail,
                        },
                    },
                ],
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "reference_metadata",
                "schema": REFERENCE_METADATA_SCHEMA,
                "strict": True,
            },
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("OpenAI response did not include message content.")
    return json.loads(content)


def main() -> None:
    args = parse_args()
    samples = [normalize_sample(sample) for sample in read_samples(args.input_json)]
    output_samples: list[dict[str, Any]] = []

    for sample in samples:
        metadata = (
            mock_metadata(sample)
            if args.backend == "mock"
            else extract_with_openai(sample, args.model, args.image_detail)
        )
        metadata["sample_id"] = sample["sample_id"]
        metadata["clip_id"] = str(sample.get("clip_id", ""))
        metadata["source_panel_id"] = str(sample["source_panel"].get("panel_id", ""))
        metadata["target_panel_id"] = str(sample["target_panel"].get("panel_id", ""))
        metadata["source_caption"] = str(sample["source_panel"].get("caption", ""))
        metadata["target_caption"] = str(sample["target_panel"].get("caption", ""))
        updated = dict(sample)
        updated["persistent_entities"] = metadata["persistent_entities"]
        updated["new_entities"] = metadata["new_entities"]
        updated["retired_entities"] = metadata["retired_entities"]
        updated["reference_metadata"] = metadata
        updated["generation_prompt"] = build_generation_prompt(updated)
        output_samples.append(updated)
        print(
            "[OK] "
            f"{updated['sample_id']}: persistent={len(updated['persistent_entities'])}, "
            f"new={len(updated['new_entities'])}, retired={len(updated['retired_entities'])}"
        )

    write_samples(output_samples, args.output_json)
    print(f"[OK] wrote: {args.output_json}")


if __name__ == "__main__":
    main()
