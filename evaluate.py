from __future__ import annotations

import argparse
from pathlib import Path

from utils.dataset import load_annotations_for_clips, load_clips_meta
from utils.io import write_csv_rows, write_json
from utils.metrics import (
    compute_clip_metrics,
    compute_object_metrics,
    compute_summary,
    read_manual_eval_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate non-subject entity continuity from manual presence labels."
    )
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--clips_meta", type=Path, required=True)
    parser.add_argument("--annotations_dir", type=Path, required=True)
    parser.add_argument("--manual_eval_csv", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--presence_mode",
        choices=["manual_csv", "stub"],
        default="manual_csv",
        help="manual_csv reads object presence/category from csv; stub marks all GT objects present.",
    )
    parser.add_argument(
        "--stub_present",
        action="store_true",
        help="When presence_mode=stub, mark every GT object as present and category-correct.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.presence_mode == "manual_csv" and args.manual_eval_csv is None:
        raise ValueError("--manual_eval_csv is required when --presence_mode manual_csv")

    clips = load_clips_meta(args.clips_meta)
    clips = load_annotations_for_clips(
        clips=clips,
        annotations_dir=args.annotations_dir,
        dataset_dir=args.dataset_dir,
        strict=False,
    )
    manual_records = read_manual_eval_csv(args.manual_eval_csv)

    object_rows = compute_object_metrics(
        clips=clips,
        manual_records=manual_records,
        presence_mode=args.presence_mode,
        stub_present=args.stub_present,
    )
    clip_rows = compute_clip_metrics(object_rows)
    summary = compute_summary(clips, object_rows, clip_rows)

    metrics_dir = args.output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    write_csv_rows(object_rows, metrics_dir / "object_metrics.csv")
    write_csv_rows(clip_rows, metrics_dir / "clip_metrics.csv")
    write_json(summary, metrics_dir / "summary.json")

    print(f"[OK] Object metrics: {metrics_dir / 'object_metrics.csv'}")
    print(f"[OK] Clip metrics: {metrics_dir / 'clip_metrics.csv'}")
    print(f"[OK] Summary: {metrics_dir / 'summary.json'}")
    print(summary)


if __name__ == "__main__":
    main()
