from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.image_to_json import build_outputs
from src.vlm_client import create_vlm_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert image folders to clips.auto.json and short prompt files."
    )
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument(
        "--annotation_dir",
        type=Path,
        default=None,
        help=(
            "Optional annotation JSON directory. For each image, the script tries "
            "<clip_id>__<image_stem>.json, <image_stem>.json, and "
            "<clip_id>/<image_stem>.json."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review_output", type=Path, default=None)
    parser.add_argument("--prompt_output_dir", type=Path, default=None)
    parser.add_argument("--vlm_backend", choices=["mock", "openai"], default="mock")
    parser.add_argument(
        "--vlm_model",
        default="gpt-4o",
        help="OpenAI model to use when --vlm_backend openai.",
    )
    parser.add_argument(
        "--image_detail",
        choices=["low", "high", "auto"],
        default="high",
        help="OpenAI image detail level when --vlm_backend openai.",
    )
    parser.add_argument(
        "--mock_outputs",
        type=Path,
        default=Path("data/mock_vlm_outputs.json"),
        help="Mock backend JSON keyed by image path, basename, or clip/frame path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vlm_client = create_vlm_client(
        backend=args.vlm_backend,
        mock_outputs_path=args.mock_outputs,
        model=args.vlm_model,
        image_detail=args.image_detail,
    )
    result = build_outputs(
        image_dir=args.image_dir,
        vlm_client=vlm_client,
        output_path=args.output,
        review_output_path=args.review_output,
        prompt_output_dir=args.prompt_output_dir,
        annotation_dir=args.annotation_dir,
    )
    print(f"[OK] Wrote clips.auto.json: {result['clips_auto']}")
    print(f"[OK] Wrote clips.review.json: {result['clips_review']}")
    for setting, paths in result["prompt_outputs"].items():
        print(f"[OK] {setting}: {paths['csv']} | {paths['jsonl']}")


if __name__ == "__main__":
    main()
