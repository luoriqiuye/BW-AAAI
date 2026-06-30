from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm


SYSTEM_PROMPT = """You are an expert annotator for black-and-white Chinese lianhuanhua comic panels.
Your task is to write concise English captions for two sequential comic panels.
The captions will be used for a reference-guided next-panel generation benchmark.
Focus on visible characters, actions, scene, and important objects.
Do not invent identities or story details that are not visually supported.
Use generic descriptions when identities are unclear.
Return valid JSON only."""

USER_PROMPT = """You are given two sequential comic panels.

Panel 1 is the source panel.
Panel 2 is the target reference panel.

Write one concise English caption for each panel.

Requirements:
1. Each caption must be one sentence.
2. The caption should describe visible characters, actions, scene, and important objects.
3. The second caption should reflect how the event progresses from the first panel.
4. Do not say "the image shows" or "this panel depicts".
5. Do not include evaluation comments.
6. Do not mention that the image is AI-generated.
7. Use generic character descriptions if identity is unclear.
8. Return JSON only.

Return format:

{
  "source_caption_en": "...",
  "target_caption_en": "..."
}"""


CAPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "source_caption_en": {"type": "string"},
        "target_caption_en": {"type": "string"},
    },
    "required": ["source_caption_en", "target_caption_en"],
}


@dataclass(frozen=True)
class ClipPair:
    book_name: str
    clip_id: str
    source_path: Path
    target_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build English-captioned input pairs for two-panel comic experiments."
    )
    parser.add_argument("--clips_dir", type=Path, default=Path("selected_clips"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("metadata/input_pairs.jsonl"))
    parser.add_argument("--output_csv", type=Path, default=Path("metadata/input_pairs.csv"))
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def scan_valid_clips(clips_dir: Path, limit: int) -> list[ClipPair]:
    if not clips_dir.exists():
        raise FileNotFoundError(f"clips_dir does not exist: {clips_dir}")
    if not clips_dir.is_dir():
        raise NotADirectoryError(f"clips_dir is not a directory: {clips_dir}")

    valid: list[ClipPair] = []
    source_images = sorted(
        [
            path
            for pattern in ("panel_001.png", "panel_001.jpg", "panel_001.jpeg")
            for path in clips_dir.rglob(pattern)
        ],
        key=lambda p: p.as_posix(),
    )
    for source_path in source_images:
        clip_dir = source_path.parent
        target_path = next(
            (
                clip_dir / name
                for name in ("panel_002.png", "panel_002.jpg", "panel_002.jpeg")
                if (clip_dir / name).exists()
            ),
            clip_dir / "panel_002.png",
        )
        if not target_path.exists():
            continue

        rel_parts = source_path.relative_to(clips_dir).parts
        if len(rel_parts) < 3:
            continue
        book_name = rel_parts[0]
        parent_names = clip_dir.relative_to(clips_dir / book_name).parts[:-1]
        group_name = next((name for name in reversed(parent_names) if name.startswith("group_")), "")
        clip_id = f"{group_name}__{clip_dir.name}" if group_name else clip_dir.name
        valid.append(
            ClipPair(
                book_name=book_name,
                clip_id=clip_id,
                source_path=source_path,
                target_path=target_path,
            )
        )
        if len(valid) >= limit:
            return valid
    return valid


def relative_path(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def image_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def verify_image_readable(image_path: Path) -> None:
    with Image.open(image_path) as image:
        image.verify()


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text)

    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(str(text))
    if parts:
        return "\n".join(parts)

    raise ValueError("VLM response did not include text output.")


def parse_caption_json(text: str) -> tuple[str, str]:
    data = json.loads(text)
    source_caption = str(data["source_caption_en"]).strip()
    target_caption = str(data["target_caption_en"]).strip()
    if not source_caption or not target_caption:
        raise ValueError("Caption JSON included an empty caption.")
    return source_caption, target_caption


def generate_captions(
    client: Any,
    model: str,
    source_path: Path,
    target_path: Path,
    max_retries: int,
) -> tuple[str, str]:
    verify_image_readable(source_path)
    verify_image_readable(target_path)

    source_data_url = image_data_url(source_path)
    target_data_url = image_data_url(target_path)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": USER_PROMPT},
                            {"type": "input_text", "text": "Panel 1 source image:"},
                            {"type": "input_image", "image_url": source_data_url},
                            {"type": "input_text", "text": "Panel 2 target reference image:"},
                            {"type": "input_image", "image_url": target_data_url},
                        ],
                    },
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "two_panel_captions",
                        "schema": CAPTION_SCHEMA,
                        "strict": True,
                    }
                },
            )
            return parse_caption_json(extract_response_text(response))
        except Exception as exc:  # noqa: BLE001 - keep one bad clip from stopping the run.
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 8.0))

    detail = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown error"
    raise RuntimeError(f"caption generation failed after {max_retries} attempts ({detail})") from last_error


def build_record(
    sample_index: int,
    clip: ClipPair,
    source_caption: str,
    target_caption: str,
    status: str,
    project_root: Path,
) -> dict[str, Any]:
    return {
        "sample_id": f"sample_{sample_index:06d}",
        "book_name": clip.book_name,
        "clip_id": clip.clip_id,
        "source_panel": {
            "panel_id": "panel_001",
            "image_path": relative_path(clip.source_path, project_root),
            "caption_en": source_caption,
        },
        "target_panel": {
            "panel_id": "panel_002",
            "reference_image_path": relative_path(clip.target_path, project_root),
            "caption_en": target_caption,
        },
        "status": status,
        "notes": "",
    }


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(record: dict[str, Any], output_path: Path) -> None:
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def sample_number(record: dict[str, Any]) -> int:
    sample_id = str(record.get("sample_id", ""))
    try:
        return int(sample_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return records


def write_csv(records: list[dict[str, Any]], output_path: Path) -> None:
    fieldnames = [
        "sample_id",
        "book_name",
        "clip_id",
        "source_image",
        "target_reference_image",
        "source_caption_en",
        "target_caption_en",
        "status",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "sample_id": record["sample_id"],
                    "book_name": record["book_name"],
                    "clip_id": record["clip_id"],
                    "source_image": record["source_panel"]["image_path"],
                    "target_reference_image": record["target_panel"]["reference_image_path"],
                    "source_caption_en": record["source_panel"]["caption_en"],
                    "target_caption_en": record["target_panel"]["caption_en"],
                    "status": record["status"],
                    "notes": record["notes"],
                }
            )


def caption_clip(
    client: Any,
    model: str,
    clip: ClipPair,
    sample_index: int,
    project_root: Path,
    max_retries: int,
) -> dict[str, Any]:
    source_caption = ""
    target_caption = ""
    status = "ready"

    try:
        source_caption, target_caption = generate_captions(
            client=client,
            model=model,
            source_path=clip.source_path,
            target_path=clip.target_path,
            max_retries=max_retries,
        )
    except Exception as exc:  # noqa: BLE001 - failed clips are written for review.
        status = "needs_review"
        print(
            f"[WARN] {clip.book_name}/{clip.clip_id}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

    return build_record(
        sample_index=sample_index,
        clip=clip,
        source_caption=source_caption,
        target_caption=target_caption,
        status=status,
        project_root=project_root,
    )


def ensure_outputs_can_be_written(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Output file(s) already exist: {joined}. Use --overwrite to replace.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    if args.overwrite and args.resume:
        raise ValueError("Use either --overwrite or --resume, not both.")

    project_root = Path.cwd()
    clips = scan_valid_clips(args.clips_dir, args.limit)

    if args.dry_run:
        print(f"Found {len(clips)} valid clip(s) in {args.clips_dir} (limit={args.limit}).")
        for index, clip in enumerate(clips, 1):
            print(
                f"{index:03d}: {clip.book_name}/{clip.clip_id} | "
                f"{relative_path(clip.source_path, project_root)} | "
                f"{relative_path(clip.target_path, project_root)}"
            )
        return 0

    if not args.resume:
        ensure_outputs_can_be_written([args.output_jsonl, args.output_csv], args.overwrite)
    else:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in the environment.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Missing package: openai. Install with: pip install -r requirements.txt") from exc

    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    records: list[dict[str, Any]] = read_jsonl(args.output_jsonl) if args.resume else []
    existing_sources = {
        str(record.get("source_panel", {}).get("image_path", ""))
        for record in records
        if record.get("source_panel", {}).get("image_path")
    }
    tasks = [
        (index, clip)
        for index, clip in enumerate(clips, 1)
        if relative_path(clip.source_path, project_root) not in existing_sources
    ]
    if args.resume:
        print(f"[INFO] Resuming from {len(records)} existing record(s).")
        print(f"[INFO] {len(tasks)} remaining clip(s) to caption.")

    workers = max(1, args.workers)
    if workers == 1:
        for offset, (sample_index, clip) in enumerate(tqdm(tasks, desc="Captioning clips"), 1):
            record = caption_clip(
                client=client,
                model=args.model,
                clip=clip,
                sample_index=sample_index,
                project_root=project_root,
                max_retries=args.max_retries,
            )
            records.append(record)
            if args.resume:
                append_jsonl(record, args.output_jsonl)

            if args.sleep > 0 and offset < len(tasks):
                time.sleep(args.sleep)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    caption_clip,
                    client,
                    args.model,
                    clip,
                    sample_index,
                    project_root,
                    args.max_retries,
                )
                for sample_index, clip in tasks
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Captioning clips"):
                record = future.result()
                records.append(record)
                if args.resume:
                    append_jsonl(record, args.output_jsonl)

    records.sort(key=sample_number)
    write_jsonl(records, args.output_jsonl)
    if not args.resume:
        pass
    write_csv(records, args.output_csv)
    print(f"[OK] Wrote {len(records)} records to {args.output_jsonl}")
    print(f"[OK] Wrote manual-check CSV to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
