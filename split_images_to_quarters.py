#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def image_paths(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def output_paths(src: Path, input_root: Path, output_root: Path) -> list[Path]:
    rel = src.relative_to(input_root)
    target_dir = output_root / rel.parent
    stem = src.stem
    return [target_dir / f"{stem}_q{i}.png" for i in range(1, 5)]


def split_one(args: tuple[str, str, str, bool]) -> tuple[str, str]:
    src_s, input_root_s, output_root_s, overwrite = args
    src = Path(src_s)
    input_root = Path(input_root_s)
    output_root = Path(output_root_s)
    targets = output_paths(src, input_root, output_root)

    if not overwrite and all(p.exists() for p in targets):
        return "skipped", src_s

    targets[0].parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as im:
        im.load()
        width, height = im.size
        mid_x = width // 2
        mid_y = height // 2
        boxes = [
            (0, 0, mid_x, mid_y),
            (mid_x, 0, width, mid_y),
            (0, mid_y, mid_x, height),
            (mid_x, mid_y, width, height),
        ]
        for target, box in zip(targets, boxes):
            if overwrite or not target.exists():
                im.crop(box).save(target)

    return "done", src_s


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split every image in a folder tree into four quadrants."
    )
    parser.add_argument(
        "--input",
        default="/home/jjia592/project/origin_png_data",
        help="Input image folder.",
    )
    parser.add_argument(
        "--output",
        default="/home/jjia592/project/data",
        help="Output folder.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) // 2)),
        help="Parallel worker count.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs even when all four quadrant files exist.",
    )
    args = parser.parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()
    paths = image_paths(input_root)
    total = len(paths)
    print(f"Found {total} images")
    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(f"Workers: {args.workers}")

    done = 0
    skipped = 0
    failed = 0
    work = [
        (str(path), str(input_root), str(output_root), args.overwrite)
        for path in paths
    ]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(split_one, item) for item in work]
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                status, src = future.result()
            except Exception as exc:
                failed += 1
                print(f"[{index}/{total}] ERROR: {exc}", flush=True)
                continue

            if status == "skipped":
                skipped += 1
            else:
                done += 1

            if index == total or index % 100 == 0:
                print(
                    f"[{index}/{total}] done={done} skipped={skipped} failed={failed}",
                    flush=True,
                )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
