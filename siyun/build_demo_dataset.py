#!/usr/bin/env python3
"""
Build a lightweight demo dataset from PDFs.

Dependencies:
    pymupdf
    pillow
    pandas

Install missing dependencies with:
    pip install pymupdf pillow pandas
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


INSTALL_COMMAND = "pip install pymupdf pillow pandas"
fitz = None
Image = None
pd = None


def import_dependencies():
    missing = []
    try:
        import fitz  # type: ignore
    except ImportError:
        fitz = None
        missing.append("pymupdf")

    try:
        from PIL import Image  # type: ignore
    except ImportError:
        Image = None
        missing.append("pillow")

    try:
        import pandas as pd  # type: ignore
    except ImportError:
        pd = None
        missing.append("pandas")

    if missing:
        names = ", ".join(missing)
        raise SystemExit(
            f"Missing required package(s): {names}\n"
            f"Install them with:\n    {INSTALL_COMMAND}"
        )

    return fitz, Image, pd


@dataclass(frozen=True)
class ValidPage:
    pdf_path: Path
    pdf_name: str
    page_index: int
    source_page: int


@dataclass
class PdfStats:
    pdf_name: str
    total_pages: int = 0
    valid_pages: int = 0
    selected_single_pages: int = 0
    selected_multi_pages: int = 0
    skip_reasons: Counter[str] | None = None

    def __post_init__(self) -> None:
        if self.skip_reasons is None:
            self.skip_reasons = Counter()


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_input = project_root / "data01_三国演义"

    parser = argparse.ArgumentParser(
        description="Render selected PDF pages into a 40 single + 10x4 multi-frame demo dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=default_input, help="PDF source directory.")
    parser.add_argument("--output", type=Path, default=script_dir, help="Dataset output root.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated outputs.")
    parser.add_argument("--single-count", type=int, default=40, help="Number of single-frame images.")
    parser.add_argument("--multi-clips", type=int, default=10, help="Number of multi-frame clips.")
    parser.add_argument("--frames-per-clip", type=int, default=4, help="Frames per multi-frame clip.")
    parser.add_argument("--max-long-edge", type=int, default=1536, help="Maximum output long edge in pixels.")
    parser.add_argument("--analysis-long-edge", type=int, default=320, help="Long edge used for blank-page analysis.")
    parser.add_argument("--white-threshold", type=int, default=246, help="Pixels >= this gray value count as white.")
    parser.add_argument("--ink-threshold", type=int, default=235, help="Pixels < this gray value count as content ink.")
    parser.add_argument("--dark-threshold", type=int, default=80, help="Pixels < this gray value count as dark content.")
    parser.add_argument("--max-white-ratio", type=float, default=0.985, help="Skip page if white ratio is above this.")
    parser.add_argument("--min-ink-ratio", type=float, default=0.015, help="Skip page if ink ratio is below this.")
    parser.add_argument("--min-dark-ratio", type=float, default=0.004, help="Skip page if dark ratio is below this.")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def prepare_output_dirs(output_root: Path, overwrite: bool) -> None:
    targets = [
        output_root / "images" / "single",
        output_root / "images" / "multi",
        output_root / "metadata",
        output_root / "prompts",
        output_root / "outputs" / "mock",
        output_root / "outputs" / "sdxl",
        output_root / "outputs" / "flux",
        output_root / "eval",
        output_root / "report",
    ]

    generated_targets = [
        output_root / "images" / "single",
        output_root / "images" / "multi",
        output_root / "metadata" / "dataset_index.csv",
        output_root / "metadata" / "selection_report.csv",
    ]

    existing_payloads = [path for path in generated_targets if path.exists()]
    non_empty_dirs = [
        path
        for path in existing_payloads
        if path.is_dir() and any(path.iterdir())
    ]
    existing_files = [path for path in existing_payloads if path.is_file()]

    if (non_empty_dirs or existing_files) and not overwrite:
        found = "\n".join(f"  - {path}" for path in non_empty_dirs + existing_files)
        raise SystemExit(
            "Refusing to overwrite existing generated outputs. Re-run with --overwrite.\n"
            f"Existing paths:\n{found}"
        )

    if overwrite:
        for path in generated_targets:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

    for path in targets:
        path.mkdir(parents=True, exist_ok=True)


def discover_pdfs(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {input_dir}")

    pdfs = sorted(input_dir.rglob("*.pdf"), key=lambda path: path.name)
    if not pdfs:
        raise SystemExit(f"No PDF files found under: {input_dir}")
    return pdfs


def page_to_analysis_image(page, long_edge: int):
    rect = page.rect
    scale = min(long_edge / max(rect.width, rect.height), 2.0)
    matrix = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False, colorspace=fitz.csRGB)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if max(image.size) > long_edge:
        image.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return image


def classify_page(page, page_index: int, args: argparse.Namespace) -> tuple[bool, str]:
    if page_index == 0:
        return False, "first_page"

    text = page.get_text("text").strip()
    image_count = len(page.get_images(full=True))
    if image_count == 0 and len(text) >= 120:
        return False, "text_only"

    image = page_to_analysis_image(page, args.analysis_long_edge).convert("L")
    hist = image.histogram()
    total = image.width * image.height
    white_ratio = sum(hist[args.white_threshold :]) / total
    ink_ratio = sum(hist[: args.ink_threshold]) / total
    dark_ratio = sum(hist[: args.dark_threshold]) / total

    if white_ratio >= args.max_white_ratio:
        return False, "mostly_white"
    if ink_ratio < args.min_ink_ratio or dark_ratio < args.min_dark_ratio:
        return False, "too_little_content"

    return True, "valid"


def scan_valid_pages(pdfs: Iterable[Path], args: argparse.Namespace) -> tuple[list[ValidPage], dict[str, PdfStats]]:
    valid_pages: list[ValidPage] = []
    stats: dict[str, PdfStats] = {}

    for pdf_path in pdfs:
        pdf_name = pdf_path.name
        try:
            doc = fitz.open(pdf_path)
        except Exception as exc:
            stats[pdf_name] = PdfStats(pdf_name=pdf_name, skip_reasons=Counter({"open_error": 1}))
            print(f"Warning: could not open {pdf_name}: {exc}", file=sys.stderr)
            continue

        pdf_stats = PdfStats(pdf_name=pdf_name, total_pages=doc.page_count)
        stats[pdf_name] = pdf_stats

        for page_index in range(doc.page_count):
            try:
                is_valid, reason = classify_page(doc.load_page(page_index), page_index, args)
            except Exception as exc:
                is_valid = False
                reason = "render_error"
                print(f"Warning: could not inspect {pdf_name} page {page_index + 1}: {exc}", file=sys.stderr)

            if is_valid:
                pdf_stats.valid_pages += 1
                valid_pages.append(
                    ValidPage(
                        pdf_path=pdf_path,
                        pdf_name=pdf_name,
                        page_index=page_index,
                        source_page=page_index + 1,
                    )
                )
            else:
                pdf_stats.skip_reasons[reason] += 1

        doc.close()

    return valid_pages, stats


def spread_order(items: list[str]) -> list[str]:
    if not items:
        return []

    remaining = list(range(len(items)))
    order: list[str] = []
    while remaining:
        if len(remaining) == 1:
            index = remaining.pop(0)
        else:
            index = remaining.pop(len(remaining) // 2)
        order.append(items[index])
    return order


def stable_offset(name: str, modulo: int) -> int:
    if modulo <= 1:
        return 0
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulo


def group_valid_pages(valid_pages: Iterable[ValidPage]) -> dict[str, list[ValidPage]]:
    grouped: dict[str, list[ValidPage]] = defaultdict(list)
    for page in valid_pages:
        grouped[page.pdf_name].append(page)
    for pages in grouped.values():
        pages.sort(key=lambda item: item.source_page)
    return dict(grouped)


def find_clip_candidates(
    pages: list[ValidPage], frames_per_clip: int
) -> list[tuple[ValidPage, ...]]:
    by_page = {page.source_page: page for page in pages}
    candidates: list[tuple[ValidPage, ...]] = []

    for page in pages:
        segment_pages = [
            by_page.get(source_page)
            for source_page in range(page.source_page, page.source_page + frames_per_clip)
        ]
        if all(segment_pages):
            candidates.append(tuple(segment_pages))

    return candidates


def select_multi_clips(
    grouped: dict[str, list[ValidPage]], clip_count: int, frames_per_clip: int
) -> list[tuple[ValidPage, ...]]:
    per_pdf_candidates = {
        pdf_name: find_clip_candidates(pages, frames_per_clip)
        for pdf_name, pages in grouped.items()
    }
    per_pdf_candidates = {
        pdf_name: candidates
        for pdf_name, candidates in per_pdf_candidates.items()
        if candidates
    }

    possible_pdf_count = len(per_pdf_candidates)
    possible_clip_count = sum(len(candidates) for candidates in per_pdf_candidates.values())
    if possible_clip_count < clip_count:
        raise SystemExit(
            f"Not enough valid {frames_per_clip}-page consecutive clips. "
            f"Need {clip_count}, available {possible_clip_count} across {possible_pdf_count} PDFs."
        )

    selected: list[tuple[ValidPage, ...]] = []
    used_pages: set[tuple[str, int]] = set()
    pdf_order = spread_order(sorted(per_pdf_candidates))
    round_index = 0

    while len(selected) < clip_count:
        made_progress = False
        for pdf_name in pdf_order:
            if len(selected) >= clip_count:
                break

            candidates = per_pdf_candidates[pdf_name]
            start = stable_offset(f"{pdf_name}:{round_index}", len(candidates))
            ordered_candidates = candidates[start:] + candidates[:start]

            for candidate in ordered_candidates:
                keys = {(page.pdf_name, page.source_page) for page in candidate}
                if keys & used_pages:
                    continue
                selected.append(candidate)
                used_pages.update(keys)
                made_progress = True
                break

        if not made_progress:
            raise SystemExit(
                f"Could only select {len(selected)} non-overlapping multi clips; "
                f"need {clip_count}."
            )
        round_index += 1

    return selected


def select_single_pages(
    grouped: dict[str, list[ValidPage]],
    single_count: int,
    excluded_pages: set[tuple[str, int]],
) -> list[ValidPage]:
    candidates_by_pdf = {
        pdf_name: [
            page
            for page in pages
            if (page.pdf_name, page.source_page) not in excluded_pages
        ]
        for pdf_name, pages in grouped.items()
    }
    candidates_by_pdf = {
        pdf_name: pages
        for pdf_name, pages in candidates_by_pdf.items()
        if pages
    }

    available = sum(len(pages) for pages in candidates_by_pdf.values())
    if available < single_count:
        raise SystemExit(
            f"Not enough valid pages for singles after reserving multi frames. "
            f"Need {single_count}, available {available}."
        )

    selected: list[ValidPage] = []
    pdf_order = spread_order(sorted(candidates_by_pdf))
    cursors = {pdf_name: stable_offset(pdf_name, len(pages)) for pdf_name, pages in candidates_by_pdf.items()}

    while len(selected) < single_count:
        made_progress = False
        for pdf_name in pdf_order:
            if len(selected) >= single_count:
                break

            pages = candidates_by_pdf[pdf_name]
            if not pages:
                continue

            cursor = cursors[pdf_name] % len(pages)
            selected.append(pages.pop(cursor))
            cursors[pdf_name] = cursor
            made_progress = True

        if not made_progress:
            break

    if len(selected) < single_count:
        raise SystemExit(f"Could only select {len(selected)} single pages; need {single_count}.")

    return selected


def render_page_to_png(page_info: ValidPage, destination: Path, max_long_edge: int) -> None:
    doc = fitz.open(page_info.pdf_path)
    try:
        page = doc.load_page(page_info.page_index)
        rect = page.rect
        scale = min(max_long_edge / max(rect.width, rect.height), 2.0)
        matrix = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=matrix, alpha=False, colorspace=fitz.csRGB)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if max(image.size) > max_long_edge:
            image.thumbnail((max_long_edge, max_long_edge), Image.Resampling.LANCZOS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG", optimize=True)
    finally:
        doc.close()


def relative_dataset_path(path: Path, output_root: Path) -> str:
    return path.relative_to(output_root).as_posix()


def write_outputs(
    output_root: Path,
    single_pages: list[ValidPage],
    multi_clips: list[tuple[ValidPage, ...]],
    stats: dict[str, PdfStats],
    args: argparse.Namespace,
) -> None:
    dataset_rows: list[dict[str, object]] = []

    for index, page in enumerate(single_pages, start=1):
        image_id = f"SP{index:03d}"
        image_path = output_root / "images" / "single" / f"{image_id}.png"
        render_page_to_png(page, image_path, args.max_long_edge)
        stats[page.pdf_name].selected_single_pages += 1
        dataset_rows.append(
            {
                "image_id": image_id,
                "task_type": "single",
                "clip_id": image_id,
                "frame_index": 1,
                "image_path": relative_dataset_path(image_path, output_root),
                "source_pdf": page.pdf_name,
                "source_page": page.source_page,
            }
        )

    for clip_index, clip in enumerate(multi_clips, start=1):
        clip_id = f"MC{clip_index:03d}"
        for frame_index, page in enumerate(clip, start=1):
            image_id = f"{clip_id}_f{frame_index:03d}"
            image_path = output_root / "images" / "multi" / clip_id / f"f{frame_index:03d}.png"
            render_page_to_png(page, image_path, args.max_long_edge)
            stats[page.pdf_name].selected_multi_pages += 1
            dataset_rows.append(
                {
                    "image_id": image_id,
                    "task_type": "multi",
                    "clip_id": clip_id,
                    "frame_index": frame_index,
                    "image_path": relative_dataset_path(image_path, output_root),
                    "source_pdf": page.pdf_name,
                    "source_page": page.source_page,
                }
            )

    report_rows: list[dict[str, object]] = []
    for pdf_name in sorted(stats):
        pdf_stats = stats[pdf_name]
        skip_reasons = pdf_stats.skip_reasons or Counter()
        report_rows.append(
            {
                "source_pdf": pdf_name,
                "total_pages": pdf_stats.total_pages,
                "valid_pages": pdf_stats.valid_pages,
                "selected_single_pages": pdf_stats.selected_single_pages,
                "selected_multi_pages": pdf_stats.selected_multi_pages,
                "skip_first_page": skip_reasons.get("first_page", 0),
                "skip_mostly_white": skip_reasons.get("mostly_white", 0),
                "skip_too_little_content": skip_reasons.get("too_little_content", 0),
                "skip_text_only": skip_reasons.get("text_only", 0),
                "skip_render_error": skip_reasons.get("render_error", 0),
                "skip_open_error": skip_reasons.get("open_error", 0),
                "skip_reason_counts": ";".join(
                    f"{reason}:{count}" for reason, count in sorted(skip_reasons.items())
                ),
            }
        )

    metadata_dir = output_root / "metadata"
    pd.DataFrame(dataset_rows).to_csv(metadata_dir / "dataset_index.csv", index=False)
    pd.DataFrame(report_rows).to_csv(metadata_dir / "selection_report.csv", index=False)


def main() -> None:
    global fitz, Image, pd

    args = parse_args()
    fitz, Image, pd = import_dependencies()
    args.input = resolve_path(args.input)
    args.output = resolve_path(args.output)

    prepare_output_dirs(args.output, args.overwrite)
    pdfs = discover_pdfs(args.input)
    valid_pages, stats = scan_valid_pages(pdfs, args)
    grouped = group_valid_pages(valid_pages)

    multi_clips = select_multi_clips(grouped, args.multi_clips, args.frames_per_clip)
    multi_page_keys = {
        (page.pdf_name, page.source_page)
        for clip in multi_clips
        for page in clip
    }
    single_pages = select_single_pages(grouped, args.single_count, multi_page_keys)

    write_outputs(args.output, single_pages, multi_clips, stats, args)

    print(f"Total PDFs found: {len(pdfs)}")
    print(f"Total valid pages: {len(valid_pages)}")
    print(f"Single images selected: {len(single_pages)}")
    print(f"Multi clips selected: {len(multi_clips)}")
    print(f"Multi frames selected: {sum(len(clip) for clip in multi_clips)}")
    print(f"Output directory: {args.output}")


if __name__ == "__main__":
    main()
