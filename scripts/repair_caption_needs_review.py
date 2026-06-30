from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from build_input_pairs import CAPTION_SCHEMA, SYSTEM_PROMPT, USER_PROMPT, extract_response_text, parse_caption_json, write_csv, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair needs_review captions in metadata/input_pairs.jsonl.")
    parser.add_argument("--input_jsonl", type=Path, default=Path("metadata/input_pairs.jsonl"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("metadata/input_pairs.jsonl"))
    parser.add_argument("--output_csv", type=Path, default=Path("metadata/input_pairs.csv"))
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--max_side", type=int, default=1536)
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def resolve_path(path_text: str, project_root: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return project_root / path


def compressed_image_data_url(image_path: Path, max_side: int, jpeg_quality: int) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def generate_compressed_captions(
    client: Any,
    model: str,
    source_path: Path,
    target_path: Path,
    max_retries: int,
    max_side: int,
    jpeg_quality: int,
) -> tuple[str, str]:
    source_data_url = compressed_image_data_url(source_path, max_side, jpeg_quality)
    target_data_url = compressed_image_data_url(target_path, max_side, jpeg_quality)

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
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 8.0))

    detail = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown error"
    raise RuntimeError(f"caption generation failed after {max_retries} attempts ({detail})") from last_error


def main() -> int:
    args = parse_args()
    project_root = Path.cwd()
    records = read_jsonl(args.input_jsonl)
    needs_review = [record for record in records if record.get("status") != "ready"]

    print(f"[INFO] Found {len(needs_review)} non-ready input pair(s).")
    for record in needs_review:
        print(
            record.get("sample_id", ""),
            record.get("book_name", ""),
            record.get("clip_id", ""),
            record.get("source_panel", {}).get("image_path", ""),
        )
    if args.dry_run:
        return 0
    if not needs_review:
        write_csv(records, args.output_csv)
        return 0

    load_dotenv(project_root / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Missing package: openai. Install with: pip install openai") from exc

    client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    fixed = 0
    for index, record in enumerate(needs_review, 1):
        source_path = resolve_path(record["source_panel"]["image_path"], project_root)
        target_path = resolve_path(record["target_panel"]["reference_image_path"], project_root)
        try:
            source_caption, target_caption = generate_compressed_captions(
                client=client,
                model=args.model,
                source_path=source_path,
                target_path=target_path,
                max_retries=args.max_retries,
                max_side=args.max_side,
                jpeg_quality=args.jpeg_quality,
            )
            record["source_panel"]["caption_en"] = source_caption
            record["target_panel"]["caption_en"] = target_caption
            record["status"] = "ready"
            record["notes"] = ""
            fixed += 1
            print(f"[OK] {record['sample_id']} repaired.")
        except Exception as exc:  # noqa: BLE001
            record["status"] = "needs_review"
            record["notes"] = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] {record.get('sample_id', '')}: {record['notes']}", file=sys.stderr)
        if args.sleep > 0 and index < len(needs_review):
            time.sleep(args.sleep)

    if args.backup and args.output_jsonl.exists():
        backup_path = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".bak")
        shutil.copy2(args.output_jsonl, backup_path)
        print(f"[OK] Wrote backup to {backup_path}")

    write_jsonl(records, args.output_jsonl)
    write_csv(records, args.output_csv)
    print(f"[OK] Repaired {fixed}/{len(needs_review)} record(s).")
    print(f"[OK] Wrote {args.output_jsonl}")
    print(f"[OK] Wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
