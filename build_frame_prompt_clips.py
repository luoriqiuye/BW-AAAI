from __future__ import annotations

import argparse
from pathlib import Path

from utils.io import read_frame_prompts_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Group frame-level prompts into clip-level contiguous segments."
    )
    parser.add_argument(
        "--frame_prompts_csv",
        type=Path,
        default=Path("dataset_v0.1/frame_prompts_doraemon.csv"),
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("dataset_v0.1/frame_prompt_doraemon_clips.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame_prompts = sorted(
        read_frame_prompts_csv(args.frame_prompts_csv).values(),
        key=lambda row: (str(row["clip_id"]), int(row["frame_index"])),
    )

    clips: list[dict[str, object]] = []
    current_clip: dict[str, object] | None = None
    current_segment: dict[str, object] | None = None
    previous_frame_index: int | None = NoneClip_001,

    for row in frame_prompts:
        clip_id = str(row["clip_id"])
        frame_index = int(row["frame_index"])

        if current_clip is None or current_clip["clip_id"] != clip_id:
            current_clip = {
                "clip_id": clip_id,
                "frame_count": 0,
                "segments": [],
            }
            clips.append(current_clip)
            current_segment = None
            previous_frame_index = None

        if current_segment is None or previous_frame_index is None or frame_index != previous_frame_index + 1:
            current_segment = {
                "start_frame_index": frame_index,
                "end_frame_index": frame_index,
                "frames": [],
            }
            current_clip["segments"].append(current_segment)

        current_segment["end_frame_index"] = frame_index
        current_segment["frames"].append(row)
        current_clip["frame_count"] = int(current_clip["frame_count"]) + 1
        previous_frame_index = frame_index

    write_json(
        {
            "source_csv": str(args.frame_prompts_csv.as_posix()),
            "clip_count": len(clips),
            "clips": clips,
        },
        args.output_json,
    )
    print(f"[OK] Wrote merged clip prompt plan to: {args.output_json}")


if __name__ == "__main__":
    main()
