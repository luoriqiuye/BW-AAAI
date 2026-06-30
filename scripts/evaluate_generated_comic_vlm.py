from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.io import read_frame_prompts_csv, read_json, write_json


EVALUATION_AGENTS = {
    "character_consistency": {
        "name": "Character Consistency Agent",
        "metric": "Character Consistency",
        "weight": 0.20,
    },
    "non_subject_entity_continuity": {
        "name": "Non-subject Entity Continuity Agent",
        "metric": "Non-subject Entity Continuity",
        "weight": 0.25,
    },
    "spatial_relational_consistency": {
        "name": "Spatial-Relational Consistency Agent",
        "metric": "Spatial-Relational Consistency",
        "weight": 0.20,
    },
    "narrative_text_coherence": {
        "name": "Narrative-Text Coherence Agent",
        "metric": "Narrative-Text Coherence",
        "weight": 0.25,
    },
    "style_consistency": {
        "name": "Style Consistency Agent",
        "metric": "Style Consistency",
        "weight": 0.10,
    },
}


SCORE_GUIDE = """Score the requested metric from 1 to 5:
1 = serious failure; mostly not satisfied.
2 = weak; a few parts work but major problems remain.
3 = partial; main idea is present but obvious issues remain.
4 = good; mostly correct with minor issues.
5 = strong; clearly satisfied.

For lianhuanhua work, strongly check these style constraints when relevant:
- black-and-white Chinese lianhuanhua comic panel
- traditional ink line-art style
- clear outlines
- ancient Chinese clothing if applicable
- no color
- no photorealism
- no 3D render
- no modern manga style
"""


VISUAL_PARSING_PROMPT = """You are the Visual Parsing Agent for a generated comic sequence.

Inputs:
- All generated panels in sequence order.
- Per-frame prompts, story beats, generation metadata, and VLM metadata.

Your task is to understand each panel and produce structured visual evidence for downstream
evaluation agents. Do not assign scores.

For every panel, identify:
- characters and their visual descriptions
- non-subject entities such as props, furniture, background objects, animals, and text-bearing objects
- scene/location
- visible action
- spatial relations between characters and objects
- concise evidence about whether the panel matches its prompt

Return JSON only.
"""


AGENT_PROMPTS = {
    "character_consistency": """You are the Character Consistency Agent.

Evaluate whether the same characters remain consistent across the sequence.
Focus only on character identity, hair, face, clothing, body shape, role continuity,
character replacement, and missing characters. Do not score objects, layout, narrative,
or style except when they directly affect character identity.
Return JSON only.
""",
    "non_subject_entity_continuity": """You are the Non-subject Entity Continuity Agent.

Evaluate continuity of non-subject entities such as doors, tables, chairs, umbrellas,
animals, letters, bags, books, tools, background objects, and other recurring props.
Focus on presence, category stability, appearance stability, state changes, disappearance,
and whether object-character relations are reasonable for the story.
Do not score main character identity, global layout, narrative coherence, or style here.
Return JSON only.
""",
    "spatial_relational_consistency": """You are the Spatial-Relational Consistency Agent.

Evaluate spatial and interaction consistency across panels.
Focus on relative positions, left/right direction, scene layout, viewpoint continuity,
character-object relations, who faces whom, who holds what, and who interacts with what.
Do not score entity identity, narrative completeness, or visual style unless they create
a spatial/relational contradiction.
Return JSON only.
""",
    "narrative_text_coherence": """You are the Narrative-Text Coherence Agent.

Evaluate whether the sequence reads as a coherent Chinese lianhuanhua comic event.
Focus on panel-prompt alignment, event progression, action continuity, missing story beats,
and whether the panels feel connected rather than unrelated images.
Do not score character or object visual identity except when it prevents the story from
being understood.
Return JSON only.
""",
    "style_consistency": """You are the Style Consistency Agent.

Evaluate black-and-white Chinese lianhuanhua style consistency across panels.
Focus on monochrome rendering, ink line-art, clear outlines, traditional comic appearance,
consistent shading/line density, and absence of color, photorealism, 3D rendering, or
modern manga/anime drift.
Do not score story, object continuity, or character identity except when style drift makes
them visually unreadable.
Return JSON only.
""",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate generated comic sequences with a multi-agent VLM rubric."
    )
    parser.add_argument(
        "--generated_dir",
        type=Path,
        required=True,
        help="Directory containing generated frame_*.png files and generation_log.json.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--source_image_dir", type=Path, default=None)
    parser.add_argument("--clips_json", type=Path, default=None)
    parser.add_argument("--prompts_csv", type=Path, default=None)
    parser.add_argument("--generation_log", type=Path, default=None)
    parser.add_argument("--clip_id", type=str, default=None)
    parser.add_argument("--backend", choices=["openai", "mock"], default="openai")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--image_detail", choices=["low", "high", "auto"], default="high")
    parser.add_argument("--rubric_csv", type=Path, default=Path("docs/evaluation_rubric.csv"))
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


def image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def read_rubric_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    return rows


def load_generation_log(generated_dir: Path, generation_log: Path | None) -> dict[str, Any]:
    path = generation_log or generated_dir / "generation_log.json"
    return read_json(path)


def resolve_generated_clip_dir(generated_dir: Path, clip_id: str | None) -> Path:
    if (generated_dir / "generation_log.json").exists():
        return generated_dir

    gen_images_dir = generated_dir / "gen_images"
    if gen_images_dir.exists():
        clip_dirs = [
            path
            for path in sorted(gen_images_dir.iterdir())
            if path.is_dir() and (path / "generation_log.json").exists()
        ]
        if clip_id:
            for path in clip_dirs:
                if path.name == clip_id:
                    return path
            raise FileNotFoundError(
                f"Clip {clip_id} not found under {gen_images_dir.as_posix()}."
            )
        if len(clip_dirs) == 1:
            return clip_dirs[0]
        if clip_dirs:
            raise ValueError(
                "Multiple generated clip dirs found. Pass --clip_id. Found: "
                + ", ".join(path.name for path in clip_dirs)
            )

    nested = [
        path
        for path in sorted(generated_dir.glob("*/generation_log.json"))
        if path.parent.is_dir()
    ]
    if clip_id:
        for path in nested:
            if path.parent.name == clip_id:
                return path.parent
    if len(nested) == 1:
        return nested[0].parent

    raise FileNotFoundError(
        "Could not find generation_log.json. Pass either a clip directory containing "
        "generation_log.json or a generation root containing gen_images/<clip_id>/generation_log.json."
    )


def resolve_path(raw_path: str | None, generated_dir: Path) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.exists():
        return path
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate
    candidate = generated_dir / path.name
    if candidate.exists():
        return candidate
    return path


def resolve_source_image(
    source_image_dir: Path | None,
    frame: dict[str, Any],
) -> Path | None:
    init_path = frame.get("init_image_path")
    if init_path:
        path = Path(str(init_path))
        if path.exists():
            return path
    if source_image_dir and frame.get("source_image_name"):
        candidates = [
            source_image_dir / str(frame["source_image_name"]),
            source_image_dir / str(frame.get("clip_id", "")) / str(frame["source_image_name"]),
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return None


def load_clips_metadata(clips_json_path: Path | None, clip_id: str | None) -> dict[int, dict[str, Any]]:
    if not clips_json_path:
        return {}
    data = read_json(clips_json_path)
    selected_clip = None
    for clip in data.get("clips", []):
        if clip_id is None or clip.get("clip_id") == clip_id:
            selected_clip = clip
            break
    if not selected_clip:
        return {}
    metadata: dict[int, dict[str, Any]] = {}
    for segment in selected_clip.get("segments", []):
        metadata[int(segment.get("frame_index", 0))] = segment
    return metadata


def load_prompt_rows(prompts_csv: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if not prompts_csv:
        return {}
    return read_frame_prompts_csv(prompts_csv)


def visual_parse_schema() -> dict[str, Any]:
    panel_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "frame_index": {"type": "integer"},
            "characters": {"type": "array", "items": {"type": "string"}},
            "non_subject_entities": {"type": "array", "items": {"type": "string"}},
            "scene": {"type": "string"},
            "action": {"type": "string"},
            "spatial_relations": {"type": "array", "items": {"type": "string"}},
            "prompt_alignment_evidence": {"type": "string"},
            "uncertainties": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "frame_index",
            "characters",
            "non_subject_entities",
            "scene",
            "action",
            "spatial_relations",
            "prompt_alignment_evidence",
            "uncertainties",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "clip_id": {"type": "string"},
            "frame_count": {"type": "integer"},
            "panels": {"type": "array", "items": panel_schema},
            "sequence_notes": {"type": "string"},
        },
        "required": ["clip_id", "frame_count", "panels", "sequence_notes"],
    }


def agent_eval_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "agent_key": {"type": "string"},
            "agent_name": {"type": "string"},
            "metric": {"type": "string"},
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "evidence": {"type": "string"},
            "failure_types": {"type": "array", "items": {"type": "string"}},
            "recommendation": {"type": "string"},
        },
        "required": [
            "agent_key",
            "agent_name",
            "metric",
            "score",
            "evidence",
            "failure_types",
            "recommendation",
        ],
    }


class Evaluator:
    def parse_visuals(self, clip_id: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    def evaluate_agent(
        self,
        agent_key: str,
        clip_id: str,
        frames: list[dict[str, Any]],
        visual_parse: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError


class MockEvaluator(Evaluator):
    def parse_visuals(self, clip_id: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "clip_id": clip_id,
            "frame_count": len(frames),
            "panels": [
                {
                    "frame_index": int(frame["frame_index"]),
                    "characters": [str(frame.get("subject_character") or "mock_character")],
                    "non_subject_entities": [
                        item.strip()
                        for item in str(frame.get("non_subject_entities") or "").split(",")
                        if item.strip()
                    ],
                    "scene": "Mock scene for pipeline validation.",
                    "action": str(frame.get("character_action") or "Mock action."),
                    "spatial_relations": ["Mock spatial relation."],
                    "prompt_alignment_evidence": "Mock visual parsing; no VLM judgment was performed.",
                    "uncertainties": ["mock"],
                }
                for frame in frames
            ],
            "sequence_notes": "Mock visual parsing completed.",
        }

    def evaluate_agent(
        self,
        agent_key: str,
        clip_id: str,
        frames: list[dict[str, Any]],
        visual_parse: dict[str, Any],
    ) -> dict[str, Any]:
        agent = EVALUATION_AGENTS[agent_key]
        return {
            "agent_key": agent_key,
            "agent_name": agent["name"],
            "metric": agent["metric"],
            "score": 3,
            "evidence": "Mock score for pipeline validation.",
            "failure_types": ["mock"],
            "recommendation": "Run with --backend openai for real VLM evaluation.",
        }


class OpenAIEvaluator(Evaluator):
    def __init__(self, model: str, image_detail: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the openai package to use --backend openai.") from exc

        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required in the environment or .env.")
        self.client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        self.model = model
        self.image_detail = image_detail

    def _create_json(self, content: list[dict[str, Any]], schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema,
                    "strict": True,
                },
            },
        )
        text = response.choices[0].message.content
        if not text:
            raise ValueError("OpenAI response did not include message content.")
        return json.loads(text)

    def _sequence_content(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact_frames = [
            {k: v for k, v in frame.items() if k not in {"generated_image_path", "source_image_path"}}
            for frame in frames
        ]
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": "Frame context JSON:\n"
                + json.dumps(compact_frames, ensure_ascii=False, separators=(",", ":")),
            },
        ]
        for frame in frames:
            content.extend(
                [
                    {"type": "text", "text": f"Generated panel frame {frame['frame_index']}:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url(Path(frame["generated_image_path"])),
                            "detail": self.image_detail,
                        },
                    },
                ]
            )
        return content

    def parse_visuals(self, clip_id: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
        content = [{"type": "text", "text": VISUAL_PARSING_PROMPT}]
        content.extend(self._sequence_content(frames))
        return self._create_json(content, "visual_parse", visual_parse_schema())

    def evaluate_agent(
        self,
        agent_key: str,
        clip_id: str,
        frames: list[dict[str, Any]],
        visual_parse: dict[str, Any],
    ) -> dict[str, Any]:
        agent = EVALUATION_AGENTS[agent_key]
        content: list[dict[str, Any]] = [
            {"type": "text", "text": AGENT_PROMPTS[agent_key] + "\n\n" + SCORE_GUIDE},
            {
                "type": "text",
                "text": "Required output identity JSON:\n"
                + json.dumps(
                    {
                        "agent_key": agent_key,
                        "agent_name": agent["name"],
                        "metric": agent["metric"],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
            {
                "type": "text",
                "text": "Visual parsing result JSON:\n"
                + json.dumps(visual_parse, ensure_ascii=False, separators=(",", ":")),
            },
        ]
        content.extend(self._sequence_content(frames))
        return self._create_json(content, f"{agent_key}_eval", agent_eval_schema())


def create_evaluator(backend: str, model: str, image_detail: str) -> Evaluator:
    if backend == "mock":
        return MockEvaluator()
    return OpenAIEvaluator(model=model, image_detail=image_detail)


def grade(score: float) -> str:
    if score >= 4.5:
        return "A"
    if score >= 3.8:
        return "B"
    if score >= 3.0:
        return "C"
    if score >= 2.0:
        return "D"
    return "F"


def collect_major_failures(agent_results: dict[str, dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for agent_key, result in agent_results.items():
        if int(result.get("score", 5)) <= 3:
            tags = ", ".join(result.get("failure_types", [])) or "no_failure_type"
            failures.append(f"{agent_key}: {tags}. {result.get('evidence', '')}")
    return failures[:12]


def build_frame_contexts(args: argparse.Namespace) -> tuple[str, list[dict[str, Any]]]:
    args.generated_dir = resolve_generated_clip_dir(args.generated_dir, args.clip_id)
    generation_log = load_generation_log(args.generated_dir, args.generation_log)
    clip_id = args.clip_id or str(generation_log.get("clip_id") or args.generated_dir.name)
    prompt_rows = load_prompt_rows(args.prompts_csv)
    clips_metadata = load_clips_metadata(args.clips_json, clip_id)

    frames: list[dict[str, Any]] = []
    for frame in generation_log.get("frames", []):
        frame_index = int(frame["frame_index"])
        generated_path = resolve_path(str(frame.get("output_path", "")), args.generated_dir)
        if generated_path is None or not generated_path.exists():
            generated_path = args.generated_dir / f"frame_{frame_index:04d}.png"
        if not generated_path.exists():
            raise FileNotFoundError(f"Generated image not found: {generated_path}")
        source_path = resolve_source_image(args.source_image_dir, frame)
        prompt_info = prompt_rows.get((clip_id, frame_index), {})
        metadata = clips_metadata.get(frame_index, {})
        frames.append(
            {
                "clip_id": clip_id,
                "frame_index": frame_index,
                "generated_image_path": str(generated_path),
                "source_image_path": str(source_path) if source_path else None,
                "prompt": prompt_info.get("prompt") or frame.get("prompt", ""),
                "subject_character": prompt_info.get("subject_character")
                or frame.get("subject_character", ""),
                "non_subject_entities": prompt_info.get("non_subject_entities")
                or frame.get("non_subject_entities", ""),
                "story_beat": prompt_info.get("story_beat")
                or metadata.get("story_beat", ""),
                "character_action": prompt_info.get("character_action")
                or metadata.get("character_action", ""),
                "motion_from_previous": prompt_info.get("motion_from_previous")
                or metadata.get("motion_from_previous", ""),
                "vlm_metadata": metadata,
                "generation_metadata": {
                    key: frame.get(key)
                    for key in [
                        "model_name",
                        "seed",
                        "width",
                        "height",
                        "generation_mode",
                        "strength",
                        "source_image_name",
                        "init_image_path",
                    ]
                    if key in frame
                },
            }
        )
    frames.sort(key=lambda item: item["frame_index"])
    return clip_id, frames


def weighted_overall(agent_results: dict[str, dict[str, Any]]) -> float:
    score = 0.0
    for agent_key, agent in EVALUATION_AGENTS.items():
        score += float(agent_results[agent_key]["score"]) * float(agent["weight"])
    return round(score, 3)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rubric_rows = read_rubric_rows(args.rubric_csv)
    write_json(rubric_rows, args.output_dir / "metric_score_rubric.json")

    clip_id, frames = build_frame_contexts(args)
    if not frames:
        raise ValueError("No frames found in generation_log.json.")

    evaluator = create_evaluator(args.backend, args.model, args.image_detail)

    visual_parse = evaluator.parse_visuals(clip_id, frames)
    visual_parse["clip_id"] = str(visual_parse.get("clip_id") or clip_id)
    visual_parse["frame_count"] = int(visual_parse.get("frame_count") or len(frames))
    write_json(visual_parse, args.output_dir / "visual_parse.json")
    print(f"[OK] visual parsing: {args.output_dir / 'visual_parse.json'}")

    agent_results: dict[str, dict[str, Any]] = {}
    for agent_key, agent in EVALUATION_AGENTS.items():
        result = evaluator.evaluate_agent(agent_key, clip_id, frames, visual_parse)
        result["agent_key"] = agent_key
        result["agent_name"] = agent["name"]
        result["metric"] = agent["metric"]
        result["score"] = int(result["score"])
        agent_results[agent_key] = result
        output_path = args.output_dir / f"agent_{agent_key}.json"
        write_json(result, output_path)
        print(f"[OK] {agent['name']}: {result['score']}")

    overall_score = weighted_overall(agent_results)
    agent_scores = {
        agent_key: {
            "agent_name": EVALUATION_AGENTS[agent_key]["name"],
            "metric": EVALUATION_AGENTS[agent_key]["metric"],
            "weight": EVALUATION_AGENTS[agent_key]["weight"],
            "score": result["score"],
            "failure_types": result.get("failure_types", []),
            "evidence": result.get("evidence", ""),
        }
        for agent_key, result in agent_results.items()
    }
    summary = {
        "clip_id": clip_id,
        "backend": args.backend,
        "model": args.model if args.backend == "openai" else "mock",
        "framework": "multi_agent_vlm_evaluation",
        "visual_parsing": {
            "agent_name": "Visual Parsing Agent",
            "scored": False,
            "output_file": "visual_parse.json",
        },
        "agent_weights": {
            key: agent["weight"] for key, agent in EVALUATION_AGENTS.items()
        },
        "agent_scores": agent_scores,
        "overall": {
            "score": overall_score,
            "grade": grade(overall_score),
            "main_failure_types": collect_major_failures(agent_results),
            "final_comment": (
                "The final score is a weighted aggregation of the five specialized "
                "evaluation agents. Visual Parsing Agent provides evidence only."
            ),
        },
    }
    write_json(summary, args.output_dir / "evaluation_summary.json")
    print(f"[OK] summary: {args.output_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()
