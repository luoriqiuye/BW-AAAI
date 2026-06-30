from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompt_builder import PROMPT_SETTINGS, write_prompt_outputs
from utils.io import read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build prompt CSV/JSONL files from clips.auto.json or reviewed clips JSON."
    )
    parser.add_argument("--clips_json", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=PROMPT_SETTINGS,
        default=list(PROMPT_SETTINGS),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clips_json = read_json(args.clips_json)
    written = write_prompt_outputs(clips_json, args.output_dir, tuple(args.settings))
    for setting, paths in written.items():
        print(f"[OK] {setting}: {paths['csv']} | {paths['jsonl']}")


if __name__ == "__main__":
    main()
