from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reference_guided import (
    OVERALL_WEIGHTS,
    compute_panel_scores,
    image_data_url,
    normalize_sample,
    openai_client,
    read_samples,
    write_csv_rows,
)
from utils.io import read_json, write_json


EVALUATION_PROMPT = """You are evaluating reference-guided next-panel comic generation.

You will receive:
- source_image: the original previous panel
- generated_target_image: the generated next panel
- source_caption
- target_caption
- persistent_entities extracted from the source panel

Evaluate two things at once:
1. Does the generated target image match the target caption?
2. Does it preserve the persistent entities from the source image?

The task is reference-guided continuation generation, not reconstruction.
The generated image should preserve persistent entities but should not copy the source panel exactly.

All metric scores must be one of: 0, 0.5, 1.
Be strict. Do not give 1 unless the visual evidence is clear in both images.
Do not infer identity only from the text prompt or the entity name. Judge by visual appearance,
role, position, clothing, body shape, facial hair/headwear, props, and relationships.
If a generated figure is merely the same broad category but lacks the source visual signature,
identity_consistency must be 0.5 at most.
If important clothing, silhouette, facial hair/headwear, or prop details drift, structural_form_consistency
must be 0.5 at most.
If the target image is close to the source composition and only weakly changes the event,
event_progression must be 0.5 at most.
If source-image text or generated-image text is unreadable, do not use it as primary evidence.
Use the visual panels as primary evidence. Text captions are only task instructions.

Strict visual caps:
- presence_consistency can be 1 only when the entity is clearly localized in the generated image.
- identity_consistency can be 1 only when distinctive visual identity is preserved, not just role or category.
- structural_form_consistency can be 1 only when silhouette, clothing/robe shape, facial hair/headwear, and major props match where applicable.
- relation_consistency can be 1 only when the entity's relation to other characters/objects matches the expected target role and remains spatially coherent.
- target_caption_alignment can be 1 only when the visual action/event is clearly shown. Do not give 1 from caption text alone.
- event_progression can be 1 only when the generated panel has a clear new narrative beat and is not mainly a re-layout of the source.

When uncertain between two scores, choose the lower score. For example, choose 0.5 instead of 1 when the
entity is plausible but not visually unmistakable.
For character identity in black-and-white line art, a score of 1 requires at least three concrete matching
visual features between source and generated target, such as face shape, facial hair, headwear, robe silhouette,
black/white clothing distribution, body build, posture, or carried object. If fewer than three distinctive
features match, identity_consistency must be 0.5 at most.
For structural_form_consistency, a score of 1 also requires at least three structural features to match.
If the reason uses vague phrases such as "similar attire", "same role", "appears to fulfill the role",
or "historical clothing" without concrete feature matches, the score must be 0.5 at most.

Panel-level scores:
- target_caption_alignment:
  1 = accurately expresses target caption
  0.5 = expresses part of target caption
  0 = clearly mismatches target caption
- style_consistency:
  1 = consistent black-and-white Chinese lianhuanhua line-art style
  0.5 = broadly similar style but linework/grayscale/rendering drifts
  0 = clearly different style, color, photorealism, 3D, or modern manga
- event_progression:
  1 = clear new event matching target caption, not copied
  0.5 = slight change but too similar to source or weak progression
  0 = mostly copies source panel with no event progression

Entity-level scores for each persistent entity:
- presence_consistency:
  1 = entity clearly appears in target
  0.5 = entity may appear but is unclear
  0 = entity disappears
- identity_consistency:
  1 = looks like the same recurring character/object
  0.5 = same category but identity/visual signature drifts
  0 = not the same entity
- structural_form_consistency:
  1 = silhouette/clothing/prop shape/local structure are preserved
  0.5 = some similar structure but important details drift
  0 = structure completely changes or is unrecognizable
- relation_consistency:
  1 = relation to characters/objects/scene reasonably continues
  0.5 = relation partly correct but incomplete or ambiguous
  0 = relation is wrong or confusing

Use failure_types such as:
missing_entity, ambiguous_entity, character_drift, object_drift, structural_drift,
relation_error, weak_target_alignment, style_drift, overcopying, partial_overcopying.

Each entity reason must mention concrete source visual evidence and concrete generated-target evidence.
Return JSON only. Do not compute weighted overall scores; the script will compute them.
"""


SCORE_SCHEMA = {"type": "number", "enum": [0, 0.5, 1]}


ENTITY_SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "entity_id": {"type": "string"},
        "name": {"type": "string"},
        "presence_consistency": SCORE_SCHEMA,
        "identity_consistency": SCORE_SCHEMA,
        "structural_form_consistency": SCORE_SCHEMA,
        "relation_consistency": SCORE_SCHEMA,
        "entity_consistency_score": {"type": "number", "minimum": 0, "maximum": 1},
        "failure_types": {"type": "array", "items": {"type": "string"}},
        "source_visual_evidence": {"type": "string"},
        "target_visual_evidence": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": [
        "entity_id",
        "name",
        "presence_consistency",
        "identity_consistency",
        "structural_form_consistency",
        "relation_consistency",
        "entity_consistency_score",
        "failure_types",
        "source_visual_evidence",
        "target_visual_evidence",
        "reason",
    ],
}


EVALUATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "sample_id": {"type": "string"},
        "entity_scores": {
            "type": "array",
            "items": ENTITY_SCORE_SCHEMA,
        },
        "panel_scores": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "reference_consistency_score": {"type": "number", "minimum": 0, "maximum": 1},
                "target_caption_alignment": SCORE_SCHEMA,
                "style_consistency": SCORE_SCHEMA,
                "event_progression": SCORE_SCHEMA,
                "overall_score": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": [
                "reference_consistency_score",
                "target_caption_alignment",
                "style_consistency",
                "event_progression",
                "overall_score",
            ],
        },
        "panel_failure_types": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": [
        "sample_id",
        "entity_scores",
        "panel_scores",
        "panel_failure_types",
        "summary",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate reference-guided generated target panels with GPT-4o."
    )
    parser.add_argument("--samples_json", type=Path, required=True)
    parser.add_argument("--generated_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--generation_log", type=Path, default=None)
    parser.add_argument("--backend", choices=["openai", "mock"], default="openai")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--image_detail", choices=["low", "high", "auto"], default="high")
    return parser.parse_args()


def generation_map(generated_dir: Path, generation_log: Path | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    log_path = generation_log or generated_dir / "generation_log.json"
    if log_path.exists():
        log = read_json(log_path)
        for row in log.get("samples", []):
            sample_id = str(row.get("sample_id", ""))
            path_raw = row.get("generated_target_image_path")
            if sample_id and path_raw:
                path = Path(str(path_raw))
                mapping[sample_id] = path if path.exists() else REPO_ROOT / path
    image_dir = generated_dir / "generated_target_images"
    if image_dir.exists():
        for path in image_dir.glob("*.png"):
            mapping.setdefault(path.stem, path)
    for path in generated_dir.glob("*.png"):
        mapping.setdefault(path.stem, path)
    return mapping


def mock_eval(sample: dict[str, Any]) -> dict[str, Any]:
    entity_scores = []
    for entity in sample.get("persistent_entities", []):
        entity_scores.append(
            {
                "entity_id": entity.get("entity_id", ""),
                "name": entity.get("name", ""),
                "presence_consistency": 0.5,
                "identity_consistency": 0.5,
                "structural_form_consistency": 0.5,
                "relation_consistency": 0.5,
                "entity_consistency_score": 0.5,
                "failure_types": ["mock"],
                "reason": "Mock score for pipeline validation.",
            }
        )
    result = {
        "sample_id": sample["sample_id"],
        "entity_scores": entity_scores,
        "panel_scores": {
            "reference_consistency_score": 0.5,
            "target_caption_alignment": 0.5,
            "style_consistency": 0.5,
            "event_progression": 0.5,
            "overall_score": 0.5,
        },
        "panel_failure_types": ["mock"],
        "summary": "Mock evaluation completed.",
    }
    compute_panel_scores(result)
    return result


def eval_with_openai(
    sample: dict[str, Any],
    generated_image_path: Path,
    model: str,
    image_detail: str,
) -> dict[str, Any]:
    client = openai_client()
    source_image_path = Path(sample["source_panel"]["image_path"])
    if not source_image_path.exists():
        raise FileNotFoundError(f"Source image not found: {source_image_path}")
    if not generated_image_path.exists():
        raise FileNotFoundError(f"Generated target image not found: {generated_image_path}")

    context = {
        "sample_id": sample["sample_id"],
        "clip_id": sample.get("clip_id", ""),
        "source_panel": sample.get("source_panel", {}),
        "target_panel": sample.get("target_panel", {}),
        "persistent_entities": sample.get("persistent_entities", []),
        "generation_prompt": sample.get("generation_prompt", ""),
    }
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": EVALUATION_PROMPT},
                    {
                        "type": "text",
                        "text": "Evaluation context JSON:\n"
                        + json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                    },
                    {"type": "text", "text": "Source image:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url(source_image_path),
                            "detail": image_detail,
                        },
                    },
                    {"type": "text", "text": "Generated target image:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url(generated_image_path),
                            "detail": image_detail,
                        },
                    },
                ],
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "reference_guided_evaluation",
                "schema": EVALUATION_SCHEMA,
                "strict": True,
            },
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("OpenAI response did not include message content.")
    result = json.loads(content)
    compute_panel_scores(result)
    return result


def flatten_entity_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    panel_scores = result.get("panel_scores", {})
    for entity_score in result.get("entity_scores", []):
        rows.append(
            {
                "sample_id": result.get("sample_id", ""),
                "entity_id": entity_score.get("entity_id", ""),
                "name": entity_score.get("name", ""),
                "presence_consistency": entity_score.get("presence_consistency"),
                "identity_consistency": entity_score.get("identity_consistency"),
                "structural_form_consistency": entity_score.get(
                    "structural_form_consistency"
                ),
                "relation_consistency": entity_score.get("relation_consistency"),
                "entity_consistency_score": entity_score.get("entity_consistency_score"),
                "failure_types": ",".join(entity_score.get("failure_types", [])),
                "source_visual_evidence": entity_score.get("source_visual_evidence", ""),
                "target_visual_evidence": entity_score.get("target_visual_evidence", ""),
                "reference_consistency_score": panel_scores.get(
                    "reference_consistency_score"
                ),
                "overall_score": panel_scores.get("overall_score"),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = [normalize_sample(sample) for sample in read_samples(args.samples_json)]
    generated = generation_map(args.generated_dir, args.generation_log)
    if not generated:
        raise FileNotFoundError(f"No generated target images found in {args.generated_dir}")

    results = []
    entity_rows = []
    for sample in samples:
        sample_id = sample["sample_id"]
        generated_image_path = generated.get(sample_id)
        if generated_image_path is None:
            raise FileNotFoundError(f"Generated image not found for sample {sample_id}")
        result = (
            mock_eval(sample)
            if args.backend == "mock"
            else eval_with_openai(sample, generated_image_path, args.model, args.image_detail)
        )
        result["generated_target_image_path"] = generated_image_path.as_posix()
        results.append(result)
        entity_rows.extend(flatten_entity_rows(result))
        print(f"[OK] {sample_id}: overall={result['panel_scores']['overall_score']}")

    panel_rows = [
        {
            "sample_id": result.get("sample_id", ""),
            "reference_consistency_score": result["panel_scores"].get(
                "reference_consistency_score"
            ),
            "target_caption_alignment": result["panel_scores"].get(
                "target_caption_alignment"
            ),
            "style_consistency": result["panel_scores"].get("style_consistency"),
            "event_progression": result["panel_scores"].get("event_progression"),
            "overall_score": result["panel_scores"].get("overall_score"),
            "panel_failure_types": ",".join(result.get("panel_failure_types", [])),
            "summary": result.get("summary", ""),
        }
        for result in results
    ]
    summary = {
        "sample_count": len(results),
        "weights": OVERALL_WEIGHTS,
        "mean_reference_consistency_score": round(
            mean(row["reference_consistency_score"] for row in panel_rows), 4
        ),
        "mean_target_caption_alignment": round(
            mean(row["target_caption_alignment"] for row in panel_rows), 4
        ),
        "mean_style_consistency": round(mean(row["style_consistency"] for row in panel_rows), 4),
        "mean_event_progression": round(mean(row["event_progression"] for row in panel_rows), 4),
        "mean_overall_score": round(mean(row["overall_score"] for row in panel_rows), 4),
    }

    write_json({"results": results}, args.output_dir / "reference_guided_eval.json")
    write_json(summary, args.output_dir / "summary.json")
    write_csv_rows(panel_rows, args.output_dir / "panel_scores.csv")
    write_csv_rows(entity_rows, args.output_dir / "entity_scores.csv")
    print(f"[OK] summary: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
