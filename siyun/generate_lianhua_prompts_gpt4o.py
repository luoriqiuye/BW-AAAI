#!/usr/bin/env python3
"""
Generate lianhuanhua text-to-image prompts from selected demo images with GPT-4o.

Dependencies:
    openai

Install missing dependencies with:
    pip install openai

Required environment:
    OPENAI_API_KEY

Default input:
    images/single/SP001.png ... SP040.png
    images/multi/MC001/f001.png ... MC010/f004.png

Default output:
    prompts/single_basic_style.csv
    prompts/multi_basic_style.csv
    prompts/prompt_generation_raw.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vlm_client import _image_data_url, _load_dotenv


SINGLE_PREFIX = (
    "A black-and-white Chinese lianhuanhua comic panel, clean ink line art, "
    "clear outlines, traditional storybook composition."
)
MULTI_PREFIX_TEMPLATE = (
    "Panel {frame_index} of the same black-and-white Chinese lianhuanhua comic sequence, "
    "clean ink line art, clear outlines, traditional storybook composition."
)
BANNED_PHRASES = (
    "source image",
    "original image",
    "pdf",
    "screenshot",
    "generate text",
    "caption",
    "speech bubble",
    "negative prompt",
)


def import_openai():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Missing required package: openai\nInstall it with:\n    pip install openai") from exc
    return OpenAI


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Use the project's OpenAI VLM method to generate lianhuanhua prompt CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--images-dir", type=Path, default=script_dir / "images", help="Input images directory.")
    parser.add_argument("--prompts-dir", type=Path, default=script_dir / "prompts", help="Output prompts directory.")
    parser.add_argument("--model", "--vlm_model", dest="model", default="gpt-4o", help="OpenAI vision-capable model.")
    parser.add_argument(
        "--image-detail",
        "--image_detail",
        dest="image_detail",
        choices=["low", "high", "auto"],
        default="high",
        help="OpenAI image detail level, matching the project's VLM client style.",
    )
    parser.add_argument("--single-count", type=int, default=40, help="Expected number of single images.")
    parser.add_argument("--multi-clips", type=int, default=10, help="Expected number of multi clips.")
    parser.add_argument("--frames-per-clip", type=int, default=4, help="Expected frames per multi clip.")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per API call.")
    parser.add_argument("--retry-sleep", type=float, default=2.0, help="Base sleep seconds between retries.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prompt outputs.")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def collect_inputs(images_dir: Path, single_count: int, multi_clips: int, frames_per_clip: int) -> tuple[list[Path], dict[str, list[Path]]]:
    single_dir = images_dir / "single"
    multi_dir = images_dir / "multi"
    single_images = sorted(single_dir.glob("SP*.png"))
    multi: dict[str, list[Path]] = {}

    for clip_dir in sorted(multi_dir.glob("MC*")):
        if not clip_dir.is_dir():
            continue
        multi[clip_dir.name] = sorted(clip_dir.glob("f*.png"))

    errors: list[str] = []
    if len(single_images) != single_count:
        errors.append(f"Expected {single_count} single images, found {len(single_images)} in {single_dir}.")
    if len(multi) != multi_clips:
        errors.append(f"Expected {multi_clips} multi clips, found {len(multi)} in {multi_dir}.")
    for clip_id, frames in multi.items():
        if len(frames) != frames_per_clip:
            errors.append(f"Expected {frames_per_clip} frames in {clip_id}, found {len(frames)}.")

    expected_singles = {f"SP{index:03d}.png" for index in range(1, single_count + 1)}
    actual_singles = {path.name for path in single_images}
    missing_singles = sorted(expected_singles - actual_singles)
    if missing_singles:
        errors.append(f"Missing single images: {', '.join(missing_singles[:10])}")

    for clip_index in range(1, multi_clips + 1):
        clip_id = f"MC{clip_index:03d}"
        if clip_id not in multi:
            errors.append(f"Missing multi clip: {clip_id}")
            continue
        expected_frames = {f"f{frame_index:03d}.png" for frame_index in range(1, frames_per_clip + 1)}
        actual_frames = {path.name for path in multi[clip_id]}
        missing_frames = sorted(expected_frames - actual_frames)
        if missing_frames:
            errors.append(f"Missing frames in {clip_id}: {', '.join(missing_frames)}")

    if errors:
        raise SystemExit("Input validation failed:\n" + "\n".join(f"- {error}" for error in errors))

    ordered_multi = {f"MC{index:03d}": multi[f"MC{index:03d}"] for index in range(1, multi_clips + 1)}
    return single_images, ordered_multi


def prepare_outputs(prompts_dir: Path, overwrite: bool) -> tuple[Path, Path, Path]:
    prompts_dir.mkdir(parents=True, exist_ok=True)
    single_csv = prompts_dir / "single_basic_style.csv"
    multi_csv = prompts_dir / "multi_basic_style.csv"
    raw_jsonl = prompts_dir / "prompt_generation_raw.jsonl"
    outputs = [single_csv, multi_csv, raw_jsonl]

    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        found = "\n".join(f"  - {path}" for path in existing)
        raise SystemExit(
            "Refusing to overwrite existing prompt outputs. Re-run with --overwrite.\n"
            f"Existing paths:\n{found}"
        )

    if overwrite:
        for path in existing:
            path.unlink()

    return single_csv, multi_csv, raw_jsonl


def response_to_json(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    if hasattr(response, "to_dict"):
        return response.to_dict()
    return {"response": str(response)}


def extract_response_text(response: Any) -> str:
    content = response.choices[0].message.content
    if not content:
        raise ValueError("OpenAI response did not include message content.")
    return content.strip()


def extract_json_object(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start_candidates = [index for index in [cleaned.find("{"), cleaned.find("[")] if index >= 0]
        if not start_candidates:
            raise
        start = min(start_candidates)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        return json.loads(cleaned[start : end + 1])


def single_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "lianhua_single_prompt",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "prompt": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
    }


def multi_response_format(frames_per_clip: int) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "lianhua_multi_prompts",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "prompts": {
                        "type": "array",
                        "minItems": frames_per_clip,
                        "maxItems": frames_per_clip,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "frame_index": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": frames_per_clip,
                                },
                                "prompt": {"type": "string"},
                            },
                            "required": ["frame_index", "prompt"],
                        },
                    },
                },
                "required": ["prompts"],
            },
        },
    }


def call_with_retries(
    client: Any,
    args: argparse.Namespace,
    input_content: list[dict[str, Any]],
    response_format: dict[str, Any],
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        try:
            return client.chat.completions.create(
                model=args.model,
                messages=[
                    {
                        "role": "user",
                        "content": input_content,
                    }
                ],
                response_format=response_format,
                temperature=0.2,
            )
        except Exception as exc:
            last_error = exc
            if attempt == args.max_retries:
                break
            time.sleep(args.retry_sleep * attempt)

    raise RuntimeError(f"OpenAI API call failed after {args.max_retries} attempts: {last_error}")


def single_instruction(image_id: str) -> str:
    return f"""
Look at this black-and-white Chinese lianhuanhua comic panel and write one text-to-image prompt in English.

Return strict JSON only:
{{"prompt": "..."}}

Rules:
- The prompt must begin exactly with: {SINGLE_PREFIX}
- Total length should be about 40 to 70 English words.
- Describe visible characters, clothing, pose, setting, composition, mood, and important objects.
- Do not mention any forbidden phrase: {", ".join(BANNED_PHRASES)}.
- Do not ask for lettering, captions, dialogue, or text inside the image.
- Keep it useful for recreating the panel as clean black-and-white Chinese lianhuanhua art.

Image id: {image_id}
""".strip()


def multi_instruction(clip_id: str, frames_per_clip: int) -> str:
    prefixes = [
        MULTI_PREFIX_TEMPLATE.format(frame_index=frame_index)
        for frame_index in range(1, frames_per_clip + 1)
    ]
    prefix_text = "\n".join(f"- frame {index}: {prefix}" for index, prefix in enumerate(prefixes, start=1))
    return f"""
Look at these {frames_per_clip} black-and-white Chinese lianhuanhua comic panels from the same sequence.
Write one English text-to-image prompt for each frame.

Return strict JSON only:
{{"prompts": [{{"frame_index": 1, "prompt": "..."}}, {{"frame_index": 2, "prompt": "..."}}, {{"frame_index": 3, "prompt": "..."}}, {{"frame_index": 4, "prompt": "..."}}]}}

Rules:
- Each prompt should be about 40 to 70 English words.
- Each prompt must begin exactly with its matching prefix:
{prefix_text}
- Keep names for recurring characters, places, and important objects consistent across all four prompts, using phrases like "the same young scholar", "the same soldier", or "the same stone bridge" when appropriate.
- Describe visible characters, clothing, poses, setting, composition, mood, and important objects.
- Do not mention any forbidden phrase: {", ".join(BANNED_PHRASES)}.
- Do not ask for lettering, captions, dialogue, or text inside the image.
- Keep all prompts useful for recreating the panels as clean black-and-white Chinese lianhuanhua art.

Clip id: {clip_id}
""".strip()


def build_single_content(image_path: Path, image_detail: str) -> list[dict[str, Any]]:
    image_id = image_path.stem
    return [
        {"type": "text", "text": single_instruction(image_id)},
        {
            "type": "image_url",
            "image_url": {
                "url": _image_data_url(image_path),
                "detail": image_detail,
            },
        },
    ]


def build_multi_content(clip_id: str, frame_paths: list[Path], image_detail: str) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": multi_instruction(clip_id, len(frame_paths))}]
    for frame_index, path in enumerate(frame_paths, start=1):
        content.append({"type": "text", "text": f"Frame {frame_index}: {path.name}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(path),
                    "detail": image_detail,
                },
            }
        )
    return content


def sanitize_prompt(prompt: str, prefix: str) -> str:
    prompt = " ".join(prompt.strip().split())
    if not prompt.startswith(prefix):
        prompt = f"{prefix} {prompt}"
    return prompt


def parse_single_prompt(text: str) -> str:
    data = extract_json_object(text)
    if not isinstance(data, dict) or not isinstance(data.get("prompt"), str):
        raise ValueError(f"Expected JSON object with string prompt, got: {text[:300]}")
    return sanitize_prompt(data["prompt"], SINGLE_PREFIX)


def parse_multi_prompts(text: str, frames_per_clip: int) -> list[dict[str, Any]]:
    data = extract_json_object(text)
    prompts = data.get("prompts") if isinstance(data, dict) else data
    if not isinstance(prompts, list):
        raise ValueError(f"Expected JSON list of prompts, got: {text[:300]}")

    by_frame: dict[int, str] = {}
    for item in prompts:
        if not isinstance(item, dict):
            continue
        frame_index = int(item.get("frame_index", 0))
        prompt = item.get("prompt")
        if isinstance(prompt, str):
            by_frame[frame_index] = prompt

    rows: list[dict[str, Any]] = []
    for frame_index in range(1, frames_per_clip + 1):
        if frame_index not in by_frame:
            raise ValueError(f"Missing prompt for frame {frame_index}: {text[:300]}")
        prefix = MULTI_PREFIX_TEMPLATE.format(frame_index=frame_index)
        rows.append({"frame_index": frame_index, "prompt": sanitize_prompt(by_frame[frame_index], prefix)})
    return rows


def append_raw(raw_jsonl: Path, record: dict[str, Any]) -> None:
    with raw_jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_single_rows(client: Any, single_images: list[Path], args: argparse.Namespace, raw_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for image_path in single_images:
        image_id = image_path.stem
        response = call_with_retries(
            client,
            args,
            build_single_content(image_path, args.image_detail),
            single_response_format(),
        )
        response_text = extract_response_text(response)
        prompt = parse_single_prompt(response_text)
        append_raw(
            raw_jsonl,
            {
                "task_type": "single",
                "clip_id": image_id,
                "image_id": image_id,
                "image_path": str(image_path),
                "response_text": response_text,
                "response_json": response_to_json(response),
            },
        )
        rows.append(
            {
                "clip_id": image_id,
                "frame_index": 1,
                "image_id": image_id,
                "prompt": prompt,
            }
        )
        print(f"Generated single prompt: {image_id}", flush=True)
    return rows


def generate_multi_rows(client: Any, multi_images: dict[str, list[Path]], args: argparse.Namespace, raw_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for clip_id, frame_paths in multi_images.items():
        response = call_with_retries(
            client,
            args,
            build_multi_content(clip_id, frame_paths, args.image_detail),
            multi_response_format(args.frames_per_clip),
        )
        response_text = extract_response_text(response)
        prompts = parse_multi_prompts(response_text, args.frames_per_clip)
        append_raw(
            raw_jsonl,
            {
                "task_type": "multi",
                "clip_id": clip_id,
                "image_paths": [str(path) for path in frame_paths],
                "response_text": response_text,
                "response_json": response_to_json(response),
            },
        )
        for item in prompts:
            frame_index = item["frame_index"]
            rows.append(
                {
                    "clip_id": clip_id,
                    "frame_index": frame_index,
                    "image_id": f"{clip_id}_f{frame_index:03d}",
                    "prompt": item["prompt"],
                }
            )
        print(f"Generated multi prompts: {clip_id}", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "frame_index", "image_id", "prompt"])
        writer.writeheader()
        writer.writerows(rows)


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text))


def mostly_english(text: str) -> bool:
    letters = re.findall(r"[A-Za-z]", text)
    non_ascii = [char for char in text if ord(char) > 127]
    return len(letters) >= 20 and len(non_ascii) <= max(3, len(text) * 0.03) and not contains_cjk(text)


def validate_rows(single_rows: list[dict[str, Any]], multi_rows: list[dict[str, Any]], args: argparse.Namespace) -> list[str]:
    errors: list[str] = []
    if len(single_rows) != args.single_count:
        errors.append(f"single_basic_style.csv should have {args.single_count} rows, got {len(single_rows)}.")
    expected_multi_rows = args.multi_clips * args.frames_per_clip
    if len(multi_rows) != expected_multi_rows:
        errors.append(f"multi_basic_style.csv should have {expected_multi_rows} rows, got {len(multi_rows)}.")

    multi_clip_ids = sorted({row["clip_id"] for row in multi_rows})
    if len(multi_clip_ids) != args.multi_clips:
        errors.append(f"multi should have {args.multi_clips} clips, got {len(multi_clip_ids)}.")

    for clip_id in multi_clip_ids:
        frames = sorted(int(row["frame_index"]) for row in multi_rows if row["clip_id"] == clip_id)
        expected_frames = list(range(1, args.frames_per_clip + 1))
        if frames != expected_frames:
            errors.append(f"{clip_id} should have frames {expected_frames}, got {frames}.")

    for row in single_rows:
        prompt = str(row["prompt"]).strip()
        if not prompt:
            errors.append(f"Empty prompt: {row['image_id']}")
        if not prompt.startswith(SINGLE_PREFIX):
            errors.append(f"Single prompt has wrong prefix: {row['image_id']}")
        validate_prompt_text(prompt, row["image_id"], errors)

    for row in multi_rows:
        prompt = str(row["prompt"]).strip()
        frame_index = int(row["frame_index"])
        expected_prefix = MULTI_PREFIX_TEMPLATE.format(frame_index=frame_index)
        if not prompt:
            errors.append(f"Empty prompt: {row['image_id']}")
        if not prompt.startswith(expected_prefix):
            errors.append(f"Multi prompt has wrong prefix: {row['image_id']}")
        validate_prompt_text(prompt, row["image_id"], errors)

    return errors


def validate_prompt_text(prompt: str, image_id: str, errors: list[str]) -> None:
    prompt_lower = prompt.lower()
    if "black-and-white chinese lianhuanhua" not in prompt_lower:
        errors.append(f"Prompt missing required phrase: {image_id}")
    if not mostly_english(prompt):
        errors.append(f"Prompt may not be English: {image_id}")
    for phrase in BANNED_PHRASES:
        if phrase in prompt_lower:
            errors.append(f"Prompt contains banned phrase '{phrase}': {image_id}")


def main() -> None:
    args = parse_args()
    args.images_dir = resolve_path(args.images_dir)
    args.prompts_dir = resolve_path(args.prompts_dir)

    _load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it or add it to a local .env file.")

    OpenAI = import_openai()
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )

    single_images, multi_images = collect_inputs(
        args.images_dir,
        args.single_count,
        args.multi_clips,
        args.frames_per_clip,
    )
    single_csv, multi_csv, raw_jsonl = prepare_outputs(args.prompts_dir, args.overwrite)

    single_rows = generate_single_rows(client, single_images, args, raw_jsonl)
    multi_rows = generate_multi_rows(client, multi_images, args, raw_jsonl)

    validation_errors = validate_rows(single_rows, multi_rows, args)
    if validation_errors:
        raise SystemExit("Prompt validation failed:\n" + "\n".join(f"- {error}" for error in validation_errors))

    write_csv(single_csv, single_rows)
    write_csv(multi_csv, multi_rows)

    print("Summary:")
    print(f"Model: {args.model}")
    print(f"Single prompts: {len(single_rows)}")
    print(f"Multi prompts: {len(multi_rows)}")
    print(f"Multi clips: {len({row['clip_id'] for row in multi_rows})}")
    print(f"Frames per clip: {args.frames_per_clip}")
    print(f"Single CSV: {single_csv}")
    print(f"Multi CSV: {multi_csv}")
    print(f"Raw JSONL: {raw_jsonl}")
    print("Validation: passed")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
