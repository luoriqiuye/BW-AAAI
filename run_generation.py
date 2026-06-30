from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from generators.factory import create_generator
from utils.dataset import load_clips_meta
from utils.io import read_frame_prompts_csv, read_prompts_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-frame T2I images for each benchmark clip."
    )
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--prompts_csv", type=Path, required=True)
    parser.add_argument("--clips_meta", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--prompt_mode", choices=["clip", "frame"], default="clip")
    parser.add_argument("--model_mode", choices=["mock", "diffusers"], default="mock")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument(
        "--clip_ids",
        type=str,
        default=None,
        help="Optional comma-separated clip ids to generate, for example Clip_001,Clip_002.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--no_safetensors", action="store_true")
    parser.add_argument("--disable_safety_checker", action="store_true")
    parser.add_argument(
        "--use_previous_frame_image",
        action="store_true",
        help=(
            "Generate the first frame from text, then use each generated frame as "
            "the init image for the next frame together with that frame's prompt."
        ),
    )
    parser.add_argument(
        "--first_frame_source_image",
        action="store_true",
        help=(
            "Use the source image for the first frame as img2img input, then use "
            "generated previous frames when --use_previous_frame_image is enabled."
        ),
    )
    parser.add_argument(
        "--use_source_frame_image",
        action="store_true",
        help="Use each frame's source image as img2img input together with that frame's prompt.",
    )
    parser.add_argument(
        "--source_image_root",
        type=Path,
        default=None,
        help=(
            "Root for source frame images. The script tries "
            "<source_image_root>/<clip_id>/<image_name> and "
            "<source_image_root>/<image_name>."
        ),
    )
    parser.add_argument(
        "--image_strength",
        type=float,
        default=0.72,
        help=(
            "Img2img strength for --use_previous_frame_image. Lower values preserve "
            "the previous frame more; higher values follow the new prompt more."
        ),
    )
    parser.add_argument(
        "--clip_fps",
        type=float,
        default=2.0,
        help="Playback FPS when merging frame images into per-clip GIFs.",
    )
    parser.add_argument(
        "--skip_clip_animation",
        action="store_true",
        help="Skip GIF export for each clip and keep only per-frame PNG files.",
    )
    return parser.parse_args()


def resolve_source_frame_image(
    source_image_root: Path | None,
    clip_id: str,
    image_name: str,
) -> Path:
    if source_image_root is None:
        raise ValueError("--source_image_root is required with --first_frame_source_image.")

    candidates = [
        source_image_root / clip_id / image_name,
        source_image_root / image_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Source frame image not found. Tried: "
        + ", ".join(path.as_posix() for path in candidates)
    )


def frame_seed(base_seed: int | None, clip_index: int, frame_index: int) -> int | None:
    if base_seed is None:
        return None
    return base_seed + clip_index * 1000 + frame_index


def save_clip_gif(frame_paths: list[Path], output_path: Path, fps: float) -> None:
    if not frame_paths:
        return

    duration_ms = max(int(1000 / max(fps, 0.1)), 1)
    frames: list[Image.Image] = []
    try:
        for frame_path in frame_paths:
            with Image.open(frame_path) as image:
                frames.append(image.convert("RGB"))
        first, *rest = frames
        output_path.parent.mkdir(parents=True, exist_ok=True)
        first.save(
            output_path,
            save_all=True,
            append_images=rest,
            duration=duration_ms,
            loop=0,
        )
    finally:
        for frame in frames:
            frame.close()


def main() -> None:
    args = parse_args()
    clip_prompts = read_prompts_csv(args.prompts_csv) if args.prompt_mode == "clip" else None
    frame_prompts = (
        read_frame_prompts_csv(args.prompts_csv) if args.prompt_mode == "frame" else None
    )
    clips = load_clips_meta(args.clips_meta)
    if args.clip_ids:
        wanted = {item.strip() for item in args.clip_ids.split(",") if item.strip()}
        clips = [clip for clip in clips if clip.clip_id in wanted]
        missing = wanted - {clip.clip_id for clip in clips}
        if missing:
            raise KeyError(f"Requested clip_ids not found in clips_meta: {sorted(missing)}")
        if not clips:
            raise ValueError("No clips selected after applying --clip_ids.")
    generator = create_generator(
        args.model_mode,
        model_name=args.model_name,
        variant=args.variant,
        use_safetensors=not args.no_safetensors,
        local_files_only=args.local_files_only,
        disable_safety_checker=args.disable_safety_checker,
    )

    gen_root = args.output_dir / "gen_images"
    gen_root.mkdir(parents=True, exist_ok=True)

    total_frames = sum(len(clip.frames) for clip in clips)
    progress = tqdm(total=total_frames, desc="Generating frames")
    clips_manifest: list[dict[str, object]] = []

    for clip in clips:
        if args.prompt_mode == "clip" and clip.clip_id not in (clip_prompts or {}):
            raise KeyError(
                f"Prompt not found for {clip.clip_id}. Add it to {args.prompts_csv}."
            )

        clip_dir = gen_root / clip.clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_prompt = clip_prompts[clip.clip_id] if clip_prompts else None
        generation_log: list[dict[str, object]] = []
        frame_paths: list[Path] = []
        previous_frame_image: Image.Image | None = None
        previous_frame_path: Path | None = None

        for frame in clip.frames:
            frame_prompt_info = None
            if args.prompt_mode == "frame":
                frame_key = (clip.clip_id, frame.frame_index)
                frame_prompt_info = (frame_prompts or {}).get(frame_key)
                if frame_prompt_info is None:
                    raise KeyError(
                        "Frame prompt not found for "
                        f"{clip.clip_id} frame {frame.frame_index}. Add it to {args.prompts_csv}."
                    )
                prompt = str(frame_prompt_info["prompt"])
            else:
                prompt = clip_prompt or ""

            seed = frame_seed(args.seed, clip.clip_index or 0, frame.frame_index)
            init_image = previous_frame_image if args.use_previous_frame_image else None
            init_image_path = previous_frame_path if args.use_previous_frame_image else None
            source_frame_image: Image.Image | None = None
            if args.use_source_frame_image or (
                args.first_frame_source_image and previous_frame_image is None
            ):
                source_frame_path = resolve_source_frame_image(
                    args.source_image_root,
                    clip.clip_id,
                    frame.image_name,
                )
                with Image.open(source_frame_path) as image:
                    source_frame_image = image.convert("RGB")
                init_image = source_frame_image
                init_image_path = source_frame_path

            result = generator.generate(
                prompt=prompt,
                seed=seed,
                width=args.width,
                height=args.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=args.negative_prompt,
                init_image=init_image,
                strength=args.image_strength if init_image is not None else None,
            )
            if source_frame_image is not None:
                source_frame_image.close()
            output_path = clip_dir / f"frame_{frame.frame_index:04d}.png"
            result.image.save(output_path)
            frame_paths.append(output_path)

            metadata = dict(result.metadata)
            metadata.update(
                {
                    "clip_id": clip.clip_id,
                    "frame_index": frame.frame_index,
                    "output_path": str(output_path.as_posix()),
                    "source_image_name": frame.image_name,
                    "source_json_name": frame.json_name,
                    "prompt_mode": args.prompt_mode,
                    "use_previous_frame_image": args.use_previous_frame_image,
                    "first_frame_source_image": args.first_frame_source_image,
                    "use_source_frame_image": args.use_source_frame_image,
                    "init_image_path": str(init_image_path.as_posix())
                    if init_image_path
                    else None,
                    "previous_frame_image_path": str(previous_frame_path.as_posix())
                    if previous_frame_path
                    else None,
                }
            )
            if frame_prompt_info is not None:
                metadata["subject_character"] = frame_prompt_info["subject_character"]
                metadata["non_subject_entities"] = frame_prompt_info["non_subject_entities"]
            generation_log.append(metadata)
            if previous_frame_image is not None:
                previous_frame_image.close()
            previous_frame_image = result.image.convert("RGB")
            previous_frame_path = output_path
            progress.update(1)

        if previous_frame_image is not None:
            previous_frame_image.close()

        clip_animation_path = None
        if not args.skip_clip_animation:
            clip_animation = clip_dir / "clip.gif"
            save_clip_gif(frame_paths, clip_animation, fps=args.clip_fps)
            clip_animation_path = str(clip_animation.as_posix())

        write_json(
            {
                "clip_id": clip.clip_id,
                "prompt_mode": args.prompt_mode,
                "prompt": clip_prompt,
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
                "use_previous_frame_image": args.use_previous_frame_image,
                "first_frame_source_image": args.first_frame_source_image,
                "use_source_frame_image": args.use_source_frame_image,
                "source_image_root": args.source_image_root.as_posix()
                if args.source_image_root
                else None,
                "image_strength": args.image_strength,
                "clip_fps": args.clip_fps,
                "clip_animation_path": clip_animation_path,
                "frames": generation_log,
            },
            clip_dir / "generation_log.json",
        )
        clips_manifest.append(
            {
                "clip_id": clip.clip_id,
                "frame_count": len(generation_log),
                "prompt_mode": args.prompt_mode,
                "clip_dir": str(clip_dir.as_posix()),
                "clip_animation_path": clip_animation_path,
            }
        )

    progress.close()
    write_json(
        {
            "prompt_mode": args.prompt_mode,
            "clip_fps": args.clip_fps,
            "model_mode": args.model_mode,
            "model_name": args.model_name or generator.model_name,
            "use_previous_frame_image": args.use_previous_frame_image,
            "first_frame_source_image": args.first_frame_source_image,
            "use_source_frame_image": args.use_source_frame_image,
            "source_image_root": args.source_image_root.as_posix()
            if args.source_image_root
            else None,
            "image_strength": args.image_strength,
            "clips": clips_manifest,
        },
        gen_root / "clips_manifest.json",
    )
    print(f"[OK] Generated images saved to: {gen_root}")


if __name__ == "__main__":
    main()
