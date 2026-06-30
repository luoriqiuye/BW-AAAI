from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://api.tryallai.com/v1"
MODEL_OUTPUT_DIRS = {
    "gpt-image-2": Path("gpt-image-2-output"),
    "gemini-3.1-flash-image-preview": Path("gemini-3.1-flash-image-preview-output"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the first N eligible reference-guided images through TryAllAI."
    )
    parser.add_argument("--input-jsonl", type=Path, default=Path("metadata/generation_ready.jsonl"))
    parser.add_argument("--exclude-dataset", default="001_clips900")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_OUTPUT_DIRS),
        default=sorted(MODEL_OUTPUT_DIRS),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return records


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value).strip("._") or "unknown"


def is_excluded(record: dict[str, Any], dataset_name: str) -> bool:
    if str(record.get("book_name", "")) == dataset_name:
        return True
    marker = f"split_clip_data/{dataset_name}/"
    return any(marker in str(record.get(key, "")) for key in ("source_image", "target_reference_image", "edit_prompt_path"))


def output_path(record: dict[str, Any], model: str) -> Path:
    return (
        MODEL_OUTPUT_DIRS[model]
        / safe_name(str(record["book_name"]))
        / safe_name(str(record["group_id"]))
        / safe_name(str(record["clip_id"]))
        / "generated_panel_002.png"
    )


def resolve_path(path_text: str, input_jsonl: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    for candidate in (Path.cwd() / path, input_jsonl.parent / path, input_jsonl.parent.parent / path):
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def prompt_for(record: dict[str, Any], input_jsonl: Path) -> str:
    edit_prompt_path = str(record.get("edit_prompt_path", ""))
    if edit_prompt_path:
        path = resolve_path(edit_prompt_path, input_jsonl)
        if path.exists():
            prompt = path.read_text(encoding="utf-8").strip()
            if prompt:
                return prompt
    return str(record.get("edit_prompt") or record.get("generation_prompt") or "").strip()


def api_url(base_url: str, suffix: str) -> str:
    return f"{base_url.rstrip('/')}/{suffix.lstrip('/')}"


def request_bytes(request: Request, timeout: int = 180) -> bytes:
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - endpoint is user-configured.
            return response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc


def request_json(url: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    raw = request_bytes(request)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("API returned non-JSON output.") from exc


def encode_multipart(fields: dict[str, str], image_path: Path) -> tuple[bytes, str]:
    boundary = f"----TryAllAI{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\\r\\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\\r\\n\\r\\n'.encode())
        body.extend(value.encode("utf-8"))
        body.extend(b"\\r\\n")

    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    body.extend(f"--{boundary}\\r\\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\\r\\n'.encode()
    )
    body.extend(f"Content-Type: {mime_type}\\r\\n\\r\\n".encode())
    body.extend(image_path.read_bytes())
    body.extend(b"\\r\\n")
    body.extend(f"--{boundary}--\\r\\n".encode())
    return bytes(body), boundary


def gpt_image_edit(base_url: str, api_key: str, model: str, prompt: str, image_path: Path) -> dict[str, Any]:
    body, boundary = encode_multipart({"model": model, "prompt": prompt}, image_path)
    request = Request(
        api_url(base_url, "/images/edits"),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    raw = request_bytes(request)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("GPT image endpoint returned non-JSON output.") from exc


def gemini_image_edit(base_url: str, api_key: str, model: str, prompt: str, image_path: Path) -> dict[str, Any]:
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_data}"}},
                ],
            }
        ],
        "modalities": ["text", "image"],
    }
    return request_json(api_url(base_url, "/chat/completions"), payload, api_key)


def image_candidates(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key in ("b64_json", "url"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate:
                yield candidate
        for key in ("image", "image_url"):
            nested = value.get(key)
            if isinstance(nested, str):
                yield nested
            else:
                yield from image_candidates(nested)
        for key in ("data", "images", "content", "choices", "message"):
            if key in value:
                yield from image_candidates(value[key])
    elif isinstance(value, list):
        for item in value:
            yield from image_candidates(item)
    elif isinstance(value, str):
        for match in re.finditer(r"data:image/[^;,]+;base64,[A-Za-z0-9+/=\\s]+", value):
            yield match.group(0)
        for match in re.finditer(r"https?://[^\s)\"']+", value):
            yield match.group(0)


def decode_image(response: dict[str, Any], api_key: str) -> bytes:
    for candidate in image_candidates(response):
        if candidate.startswith("data:image/"):
            _, encoded = candidate.split(",", 1)
            return base64.b64decode(encoded)
        if candidate.startswith("http://") or candidate.startswith("https://"):
            request = Request(candidate, headers={"Authorization": f"Bearer {api_key}"})
            return request_bytes(request)
        try:
            return base64.b64decode(candidate, validate=True)
        except ValueError:
            continue
    raise RuntimeError("API response did not include a downloadable image.")


def generate(model: str, record: dict[str, Any], args: argparse.Namespace, base_url: str, api_key: str) -> bytes:
    image_path = resolve_path(str(record["source_image"]), args.input_jsonl)
    if not image_path.exists():
        raise FileNotFoundError(f"Source image does not exist: {image_path}")
    prompt = prompt_for(record, args.input_jsonl)
    if not prompt:
        raise ValueError("No edit prompt is available for this record.")
    # TryAllAI accepts both requested models through its OpenAI-compatible
    # multimodal chat endpoint; this reliably preserves the source-image input.
    response = gemini_image_edit(base_url, api_key, model, prompt, image_path)
    return decode_image(response, api_key)


def main() -> int:
    args = parse_args()
    load_dotenv(Path(".env"))
    load_dotenv(Path(".env.tryallai"))
    api_key = os.environ.get("TRYALLAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("TRYALLAI_BASE_URL") or DEFAULT_BASE_URL
    if not api_key:
        raise RuntimeError("Set TRYALLAI_API_KEY in .env before starting this script.")

    records = [
        record
        for record in read_jsonl(args.input_jsonl)
        if record.get("status") == "ready" and not is_excluded(record, args.exclude_dataset)
    ][: args.limit]
    print(f"[START] selected_records={len(records)} excluded_dataset={args.exclude_dataset}", flush=True)
    print(f"[INFO] base_url={base_url}", flush=True)

    failures = 0
    for model in args.models:
        pending = [record for record in records if args.overwrite or not output_path(record, model).exists()]
        print(f"[MODEL] {model} pending={len(pending)} skipped={len(records) - len(pending)}", flush=True)
        for index, record in enumerate(pending, 1):
            destination = output_path(record, model)
            label = f"{record['book_name']}/{record['group_id']}/{record['clip_id']}"
            if args.dry_run:
                print(f"[DRY] {model} {index}/{len(pending)} {label} -> {destination}", flush=True)
                continue
            for attempt in range(1, args.max_retries + 1):
                try:
                    image = generate(model, record, args, base_url, api_key)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(".png.tmp")
                    temporary.write_bytes(image)
                    temporary.replace(destination)
                    print(f"[OK] {model} {index}/{len(pending)} {label}", flush=True)
                    break
                except Exception as exc:  # noqa: BLE001 - do not halt the unattended batch.
                    if attempt == args.max_retries:
                        failures += 1
                        print(f"[FAIL] {model} {index}/{len(pending)} {label}: {type(exc).__name__}: {exc}", flush=True)
                    else:
                        print(f"[RETRY] {model} {index}/{len(pending)} attempt={attempt}: {type(exc).__name__}", flush=True)
                        time.sleep(args.retry_delay * attempt)

    print(f"[DONE] failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
