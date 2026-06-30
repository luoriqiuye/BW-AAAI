from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generators.factory import create_generator
from src.reference_guided import build_generation_prompt, normalize_sample, read_samples
from utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate target panels from source panel references and target captions."
    )
    parser.add_argument("--samples_json", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_mode", choices=["mock", "diffusers"], default="mock")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--no_safetensors", action="store_true")
    parser.add_argument("--disable_safety_checker", action="store_true")
    parser.add_argument(
        "--image_strength",
        type=float,
        default=0.65,
        help="Image-to-image strength. Lower preserves source more; higher follows target prompt more.",
    )
    return parser.parse_args()


def sample_seed(base_seed: int | None, sample_index: int) -> int | None:
    if base_seed is None:
        return None
    return base_seed + sample_index


def main() -> None:
    args = parse_args()
    samples = [normalize_sample(sample) for sample in read_samples(args.samples_json)]
    if not samples:
        raise ValueError("No samples found.")

    generator = create_generator(
        args.model_mode,
        model_name=args.model_name,
        variant=args.variant,
        use_safetensors=not args.no_safetensors,
        local_files_only=args.local_files_only,
        disable_safety_checker=args.disable_safety_checker,
    )

    image_dir = args.output_dir / "generated_target_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    generation_log: list[dict[str, Any]] = []

    for index, sample in enumerate(samples, start=1):
        source_panel = sample["source_panel"]
        source_image_path = Path(source_panel["image_path"])
        if not source_image_path.exists():
            raise FileNotFoundError(f"Source image not found: {source_image_path}")

        prompt = sample.get("generation_prompt") or build_generation_prompt(sample)
        seed = sample_seed(args.seed, index)
        with Image.open(source_image_path) as image:
            init_image = image.convert("RGB")
            result = generator.generate(
                prompt=prompt,
                seed=seed,
                width=args.width,
                height=args.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=args.negative_prompt,
                init_image=init_image,
                strength=args.image_strength,
            )

        output_path = image_dir / f"{sample['sample_id']}.png"
        result.image.save(output_path)
        result.image.close()

        metadata = dict(result.metadata)
        metadata.update(
            {
                "sample_id": sample["sample_id"],
                "clip_id": sample.get("clip_id", ""),
                "source_panel_id": source_panel.get("panel_id", ""),
                "target_panel_id": sample["target_panel"].get("panel_id", ""),
                "source_image_path": source_image_path.as_posix(),
                "generated_target_image_path": output_path.as_posix(),
                "source_caption": source_panel.get("caption", ""),
                "target_caption": sample["target_panel"].get("caption", ""),
                "persistent_entity_count": len(sample.get("persistent_entities", [])),
            }
        )
        generation_log.append(metadata)
        print(f"[OK] {sample['sample_id']}: {output_path}")

    write_json(
        {
            "samples_json": args.samples_json.as_posix(),
            "model_mode": args.model_mode,
            "model_name": args.model_name or generator.model_name,
            "base_seed": args.seed,
            "width": args.width,
            "height": args.height,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "negative_prompt": args.negative_prompt,
            "variant": args.variant,
            "use_safetensors": not args.no_safetensors,
            "local_files_only": args.local_files_only,
            "disable_safety_checker": args.disable_safety_checker,
            "image_strength": args.image_strength,
            "samples": generation_log,
        },
        args.output_dir / "generation_log.json",
    )
    print(f"[OK] generation log: {args.output_dir / 'generation_log.json'}")


if __name__ == "__main__":
    main()
