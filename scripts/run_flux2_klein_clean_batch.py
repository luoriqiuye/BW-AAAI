from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from generate_images import generate_one, load_pipeline, read_jsonl, safe_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate FLUX.2 Klein KV images into the clean split_clip_data-like "
            "directory layout, excluding one dataset folder."
        )
    )
    parser.add_argument("--input_jsonl", type=Path, default=Path("metadata/generation_ready.jsonl"))
    parser.add_argument("--output_dir", type=Path, default=Path("flux-output"))
    parser.add_argument("--exclude_dataset", default="001_clips900")
    parser.add_argument("--model_name", default="black-forest-labs/FLUX.2-klein-9b-kv")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=0.0)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit; 0 means all.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu_offload", action="store_true", default=True)
    parser.add_argument("--no_cpu_offload", action="store_false", dest="cpu_offload")
    parser.add_argument("--sequential_cpu_offload", action="store_true")
    return parser.parse_args()


def is_excluded(record: dict[str, Any], dataset_name: str) -> bool:
    if record.get("book_name") == dataset_name:
        return True
    marker = f"split_clip_data/{dataset_name}/"
    for key in ("source_image", "target_reference_image", "edit_prompt_path", "prompt_path"):
        if marker in str(record.get(key, "")):
            return True
    return False


def clean_output_path(record: dict[str, Any], output_dir: Path, seed: int) -> Path:
    return (
        output_dir
        / safe_name(str(record["book_name"]))
        / safe_name(str(record["group_id"]))
        / safe_name(str(record["clip_id"]))
        / f"generated_panel_002_seed{seed}.png"
    )


def build_generation_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        model_type="flux2_klein_kv",
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        true_cfg_scale=args.true_cfg_scale,
        strength=args.strength,
        height=args.height,
        width=args.width,
        cpu_offload=args.cpu_offload,
        sequential_cpu_offload=args.sequential_cpu_offload,
    )


def main() -> int:
    args = parse_args()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    records = [
        record
        for record in read_jsonl(args.input_jsonl)
        if record.get("status") == "ready" and not is_excluded(record, args.exclude_dataset)
    ]
    if args.limit > 0:
        records = records[: args.limit]

    print(f"[START] {started_at}", flush=True)
    print(f"[INFO] input_jsonl={args.input_jsonl}", flush=True)
    print(f"[INFO] output_dir={args.output_dir}", flush=True)
    print(f"[INFO] exclude_dataset={args.exclude_dataset}", flush=True)
    print(f"[INFO] records_to_process={len(records)}", flush=True)
    print(f"[INFO] overwrite={args.overwrite}", flush=True)

    if not records:
        print("[OK] No records to process.", flush=True)
        return 0

    pending_records = [
        record
        for record in records
        if args.overwrite or not clean_output_path(record, args.output_dir, args.seed).exists()
    ]
    skipped_count = len(records) - len(pending_records)
    print(f"[INFO] existing_outputs_to_skip={skipped_count}", flush=True)
    print(f"[INFO] pending_records={len(pending_records)}", flush=True)
    if not pending_records:
        print("[OK] All requested outputs already exist.", flush=True)
        return 0

    generation_args = build_generation_args(args)
    pipe = load_pipeline(
        generation_args.model_type,
        generation_args.model_name,
        generation_args.device,
        generation_args.dtype,
        cpu_offload=generation_args.cpu_offload,
        sequential_cpu_offload=generation_args.sequential_cpu_offload,
    )

    success_count = 0
    failed_count = 0
    for index, record in enumerate(pending_records, 1):
        destination = clean_output_path(record, args.output_dir, args.seed)
        label = f"{record.get('book_name')}/{record.get('group_id')}/{record.get('clip_id')}"

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp_destination = destination.with_suffix(destination.suffix + ".tmp")
            image = generate_one(pipe, record, generation_args)
            image.save(tmp_destination, format="PNG")
            tmp_destination.replace(destination)
            success_count += 1
            print(f"[OK] {index}/{len(pending_records)} {label} -> {destination}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep the unattended batch moving.
            failed_count += 1
            print(
                f"[FAIL] {index}/{len(pending_records)} {label}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[DONE] success={success_count} skipped={skipped_count} failed={failed_count}",
        flush=True,
    )
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
