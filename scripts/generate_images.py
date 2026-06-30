from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate panel_002 images from generation-ready comic prompts."
    )
    parser.add_argument("--input_jsonl", type=Path, default=Path("metadata/generation_ready.jsonl"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--model_type",
        choices=[
            "diffusers",
            "kontext",
            "qwen_edit",
            "sdxl",
            "flux2_klein_kv",
            "flux2",
            "zimage",
            "zimage_img2img",
        ],
        default="diffusers",
        help=(
            "diffusers=FLUX text-to-image, kontext=FLUX Kontext image+text, "
            "qwen_edit=Qwen Image Edit, sdxl=SDXL text-to-image, "
            "flux2_klein_kv=FLUX.2 klein 9B KV image+text, "
            "flux2=FLUX.2 dev-style image+text, "
            "zimage=Z-Image text-to-image, "
            "zimage_img2img=Z-Image image-to-image."
        ),
    )
    parser.add_argument("--model_name", default="black-forest-labs/FLUX.1-schnell")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=0.0)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompts_only", action="store_true")
    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        help="Use Diffusers model CPU offload to reduce VRAM usage.",
    )
    parser.add_argument(
        "--sequential_cpu_offload",
        action="store_true",
        help="Use slower sequential CPU offload for the lowest VRAM usage.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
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


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def safe_name(value: str) -> str:
    value = value.replace("/", "_").replace("\\", "_")
    value = re.sub(r'[<>:"|?*\x00-\x1f]', "_", value)
    value = re.sub(r"_+", "_", value).strip(" ._")
    return value or "unknown"


def model_name_safe(model_name: str) -> str:
    return safe_name(model_name)


def relative_path(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_path(path_text: str, input_jsonl: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidates = [
        Path.cwd() / path,
        input_jsonl.parent / path,
        input_jsonl.parent.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def expected_image_path(record: dict[str, Any], output_dir: Path, model_name: str, seed: int) -> Path:
    return (
        output_dir
        / "generated_images"
        / model_name_safe(model_name)
        / safe_name(record["book_name"])
        / safe_name(record["group_id"])
        / safe_name(record["clip_id"])
        / f"generated_panel_002_seed{seed}.png"
    )


def ensure_outputs_can_be_written(records_path: Path, csv_path: Path, overwrite: bool, resume: bool) -> None:
    if not overwrite and not resume:
        existing = [path for path in [records_path, csv_path] if path.exists()]
        if existing:
            joined = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"Output file(s) already exist: {joined}. Use --overwrite or --resume.")
    records_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)


def torch_dtype(dtype: str) -> Any:
    import torch

    if dtype == "bf16":
        return torch.bfloat16
    if dtype == "fp16":
        return torch.float16
    return torch.float32


def load_pipeline(
    model_type: str,
    model_name: str,
    device: str,
    dtype: str,
    cpu_offload: bool = False,
    sequential_cpu_offload: bool = False,
) -> Any:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Use --device cpu for a slow smoke test, or run in an environment with working CUDA."
        )
    if device == "cpu" and dtype != "fp32":
        print("[WARN] CPU generation works best with --dtype fp32; overriding dtype to fp32.", file=sys.stderr)
        dtype = "fp32"

    if model_type == "flux2":
        from diffusers import Flux2Pipeline

        pipe = Flux2Pipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "flux2_klein_kv":
        from diffusers import Flux2KleinKVPipeline

        pipe = Flux2KleinKVPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "kontext":
        from diffusers import FluxKontextPipeline

        pipe = FluxKontextPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "qwen_edit":
        from diffusers import QwenImageEditPipeline

        pipe = QwenImageEditPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "sdxl":
        from diffusers import StableDiffusionXLPipeline

        pipe = StableDiffusionXLPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "zimage":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    elif model_type == "zimage_img2img":
        from diffusers import ZImageImg2ImgPipeline

        pipe = ZImageImg2ImgPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))
    else:
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(model_name, torch_dtype=torch_dtype(dtype))

    if sequential_cpu_offload:
        if device != "cuda":
            raise RuntimeError("--sequential_cpu_offload requires --device cuda.")
        pipe.enable_sequential_cpu_offload()
    elif cpu_offload:
        if device != "cuda":
            raise RuntimeError("--cpu_offload requires --device cuda.")
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    return pipe


def make_base_record(
    record: dict[str, Any],
    generated_image: Path,
    args: argparse.Namespace,
    status: str,
    error: str = "",
) -> dict[str, Any]:
    prompt = resolve_generation_prompt(record, args)
    return {
        "sample_id": record["sample_id"],
        "book_name": record["book_name"],
        "original_clip_id": record["original_clip_id"],
        "group_id": record["group_id"],
        "clip_id": record["clip_id"],
        "source_image": record["source_image"],
        "target_reference_image": record["target_reference_image"],
        "generated_image": relative_path(generated_image, Path.cwd()),
        "prompt_path": record["prompt_path"],
        "edit_prompt_path": record.get("edit_prompt_path", ""),
        "source_caption_en": record["source_caption_en"],
        "target_caption_en": record["target_caption_en"],
        "generation_prompt": prompt,
        "persistent_entities": record.get("persistent_entities", []),
        "entity_status": record.get("entity_status", ""),
        "generation_model": args.model_name,
        "model_type": args.model_type,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "true_cfg_scale": args.true_cfg_scale,
        "strength": args.strength,
        "status": status,
        "error": error,
    }


def compact_kontext_prompt(record: dict[str, Any]) -> str:
    entity_names = [
        str(entity.get("name", "")).strip()
        for entity in record.get("persistent_entities", [])
        if str(entity.get("name", "")).strip()
    ]
    entities_text = ", ".join(entity_names[:5]) or "the recurring characters and objects"
    return (
        "Transform the reference comic panel into the next story panel. "
        f"Target scene: {record['target_caption_en']} "
        f"Keep these shared entities recognizable: {entities_text}. "
        "Preserve black-and-white Chinese lianhuanhua ink line art. "
        "Change poses, actions, and composition to show story progression. "
        "Do not copy the source panel. No speech bubbles, printed captions, borders, color, or photorealism."
    )


def read_prompt_file(path_text: str, input_jsonl: Path) -> str:
    if not path_text:
        return ""
    path = resolve_path(path_text, input_jsonl)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def resolve_generation_prompt(record: dict[str, Any], args: argparse.Namespace) -> str:
    if args.model_type in {"kontext", "qwen_edit", "flux2_klein_kv", "flux2", "zimage_img2img"}:
        prompt_from_file = read_prompt_file(str(record.get("edit_prompt_path", "")), args.input_jsonl)
        if prompt_from_file:
            return prompt_from_file
        edit_prompt = str(record.get("edit_prompt", "")).strip()
        if edit_prompt:
            return edit_prompt
        return compact_kontext_prompt(record)
    return str(record["generation_prompt"])


def generate_one(pipe: Any, record: dict[str, Any], args: argparse.Namespace) -> Image.Image:
    import torch

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    prompt = resolve_generation_prompt(record, args)

    if args.model_type in {"kontext", "qwen_edit", "flux2_klein_kv", "zimage_img2img"}:
        source_image_path = resolve_path(record["source_image"], args.input_jsonl)
        if not source_image_path.exists():
            raise FileNotFoundError(f"Source image does not exist: {record['source_image']}")
        source_image = Image.open(source_image_path).convert("RGB")
        if args.model_type == "zimage_img2img":
            source_image = source_image.resize((args.width, args.height), Image.Resampling.LANCZOS)
        kwargs = {
            "image": source_image,
            "prompt": prompt,
            "height": args.height,
            "width": args.width,
            "max_sequence_length": 512,
            "num_inference_steps": args.num_inference_steps,
            "negative_prompt": (
                "same image, copied source panel, unchanged pose, unchanged composition, "
                "speech bubbles, printed captions, page border, color, photorealistic, 3D render"
            ),
            "generator": generator,
        }
        if args.model_type == "flux2_klein_kv":
            kwargs.pop("negative_prompt", None)
            kwargs.pop("guidance_scale", None)
        elif args.model_type == "zimage_img2img":
            kwargs["strength"] = args.strength
            kwargs["guidance_scale"] = args.guidance_scale
        elif args.model_type == "flux2":
            kwargs.pop("negative_prompt", None)
            kwargs["guidance_scale"] = args.guidance_scale
        elif args.model_type == "kontext":
            kwargs["max_area"] = args.height * args.width
            kwargs["guidance_scale"] = args.guidance_scale
        else:
            kwargs["guidance_scale"] = args.guidance_scale if args.guidance_scale else None
            kwargs["true_cfg_scale"] = args.true_cfg_scale
        result = pipe(**kwargs)
    else:
        result = pipe(
            prompt=prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )
    return result.images[0]


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "sample_id",
        "book_name",
        "original_clip_id",
        "group_id",
        "clip_id",
        "source_image",
        "target_reference_image",
        "generated_image",
        "prompt_path",
        "edit_prompt_path",
        "source_caption_en",
        "target_caption_en",
        "generation_prompt",
        "entity_status",
        "generation_model",
        "model_type",
        "seed",
        "height",
        "width",
        "num_inference_steps",
        "guidance_scale",
        "strength",
        "status",
        "error",
    ]
    rows = [{column: record.get(column, "") for column in columns} for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    output_records_path = args.output_dir / "generation_records.jsonl"
    output_csv_path = args.output_dir / "generation_records.csv"
    ensure_outputs_can_be_written(output_records_path, output_csv_path, args.overwrite, args.resume)

    input_records = [record for record in read_jsonl(args.input_jsonl) if record.get("status") == "ready"]
    input_records = input_records[: args.limit]

    raw_existing_records = read_jsonl(output_records_path) if args.resume and output_records_path.exists() else []
    existing_records = []
    seen_existing_images: set[str] = set()
    for record in raw_existing_records:
        image_text = str(record.get("generated_image", ""))
        image_path = Path(image_text)
        if image_text and not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        if record.get("status") == "success" and image_text and image_path.exists():
            if image_text not in seen_existing_images:
                existing_records.append(record)
                seen_existing_images.add(image_text)
    existing_images = {record.get("generated_image", "") for record in existing_records}

    pipe = None
    if not args.prompts_only:
        pipe = load_pipeline(
            args.model_type,
            args.model_name,
            args.device,
            args.dtype,
            cpu_offload=args.cpu_offload,
            sequential_cpu_offload=args.sequential_cpu_offload,
        )

    new_records: list[dict[str, Any]] = []
    for record in tqdm(input_records, desc="Generating images"):
        generated_image = expected_image_path(record, args.output_dir, args.model_name, args.seed)
        generated_image_rel = relative_path(generated_image, Path.cwd())
        if args.resume and generated_image.exists():
            if generated_image_rel not in existing_images:
                existing_records.append(make_base_record(record, generated_image, args, status="success"))
                existing_images.add(generated_image_rel)
            continue

        if args.prompts_only:
            new_records.append(make_base_record(record, generated_image, args, status="prompt_only"))
            continue

        try:
            generated_image.parent.mkdir(parents=True, exist_ok=True)
            image = generate_one(pipe, record, args)
            image.save(generated_image)
            new_records.append(make_base_record(record, generated_image, args, status="success"))
        except Exception as exc:  # noqa: BLE001 - keep one failed sample from stopping the batch.
            error = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] {record['sample_id']}: {error}", file=sys.stderr)
            new_records.append(make_base_record(record, generated_image, args, status="failed", error=error))

    all_records = existing_records + new_records
    write_jsonl(all_records, output_records_path)
    write_csv(all_records, output_csv_path)
    print(f"[OK] Wrote {len(all_records)} generation records to {output_records_path}")
    print(f"[OK] Wrote CSV to {output_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
