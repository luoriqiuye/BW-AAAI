from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


MODEL_DIRS = [
    ("Qwen/Qwen-Image-Edit", Path("outputs/Qwen_Qwen-Image-Edit")),
    ("black-forest-labs/FLUX.1-Kontext-dev", Path("outputs/black-forest-labs_FLUX.1-Kontext-dev")),
    ("Flux 2.-kelin", Path("outputs/Flux 2.-kelin-output")),
    ("gemini-3.1-flash-image-preview", Path("outputs/gemini-3.1-flash-image-preview-output")),
    ("gpt-image-2", Path("outputs/gpt-image-2-output")),
    ("Tongyi-MAI/Z-Image", Path("outputs/z_image_img2img_seed42/generated_images/Tongyi-MAI_Z-Image")),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def relative(path: Path) -> str:
    return path.relative_to(Path.cwd()).as_posix() if path.is_absolute() else path.as_posix()


def sample_key_from_image(path: Path, model_root: Path) -> tuple[str, str, str]:
    rel = path.relative_to(model_root)
    return rel.parts[0], rel.parts[1], rel.parts[2]


def model_slug(model_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
    return slug or "model"


def main() -> int:
    metadata = read_jsonl(Path("metadata/generation_ready.jsonl"))
    by_key = {
        (record["book_name"], record["group_id"], record["clip_id"]): record
        for record in metadata
        if record.get("status") == "ready"
    }

    output_records: list[dict[str, Any]] = []
    missing: list[str] = []
    for model_name, model_root in MODEL_DIRS:
        images = sorted(model_root.glob("*/*/*/generated_panel_002*.png"))[:100]
        if len(images) < 100:
            print(f"[WARN] {model_name}: found only {len(images)} generated images")
        for index, image_path in enumerate(images, 1):
            key = sample_key_from_image(image_path, model_root)
            base = by_key.get(key)
            if not base:
                missing.append(f"{model_name}: {relative(image_path)}")
                continue
            record = dict(base)
            record.update(
                {
                    "sample_id": f"{model_slug(model_name)}_{index:03d}_{base['sample_id']}",
                    "generated_image": relative(image_path),
                    "generation_model": model_name,
                    "model_type": model_slug(model_name),
                    "status": "success",
                    "error": "",
                }
            )
            output_records.append(record)

    if missing:
        print(f"[WARN] skipped {len(missing)} image(s) without metadata")
        for item in missing[:20]:
            print(f"[WARN] missing metadata: {item}")

    out = Path("outputs/six_model_first100_generation_records.jsonl")
    write_jsonl(output_records, out)
    print(f"[OK] wrote {len(output_records)} records to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
