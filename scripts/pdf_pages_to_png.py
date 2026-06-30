from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render every page of PDFs into PNG files while preserving source folders."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("origin_pdf_data"),
        help="Root directory containing PDFs.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("origin_png_data"),
        help="Root directory for rendered PNG pages.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for smoke tests.",
    )
    parser.add_argument(
        "--start_dir",
        type=str,
        default=None,
        help="Optional first top-level source directory to include, for example 'data14'.",
    )
    parser.add_argument(
        "--stop_after_dir",
        type=str,
        default=None,
        help="Optional last top-level source directory to include, for example 'data28'.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only count PDFs/pages and print planned output paths.",
    )
    return parser.parse_args()


def safe_stem(name: str) -> str:
    stem = Path(name).stem.strip()
    stem = re.sub(r"[\\/]+", "_", stem)
    stem = re.sub(r"\s+", " ", stem)
    return stem or "untitled"


def _dir_number(name: str) -> int | None:
    match = re.match(r"data(\d+)", name)
    return int(match.group(1)) if match else None


def _dir_limit_number(value: str | None) -> int | None:
    if not value:
        return None
    match = re.match(r"data(\d+)", value.strip())
    if match:
        return int(match.group(1))
    return int(value)


def iter_pdfs(
    input_dir: Path,
    start_dir: str | None = None,
    stop_after_dir: str | None = None,
) -> list[Path]:
    start_number = _dir_limit_number(start_dir)
    stop_number = _dir_limit_number(stop_after_dir)
    pdfs = []
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        try:
            top_dir = path.relative_to(input_dir).parts[0]
        except IndexError:
            continue
        dir_number = _dir_number(top_dir)
        if start_number is not None and (dir_number is None or dir_number < start_number):
            continue
        if stop_number is not None and (dir_number is None or dir_number > stop_number):
            continue
        pdfs.append(path)
    return sorted(pdfs)


def output_folder(input_dir: Path, output_dir: Path, pdf_path: Path) -> Path:
    relative_parent = pdf_path.parent.relative_to(input_dir)
    return output_dir / relative_parent / safe_stem(pdf_path.name)


def render_pdf(
    input_dir: Path,
    output_dir: Path,
    pdf_path: Path,
    dpi: int,
    overwrite: bool,
) -> dict[str, Any]:
    try:
        import fitz
    except ImportError as exc:
        raise ImportError("PyMuPDF is required. Install package: pymupdf") from exc

    out_dir = output_folder(input_dir, output_dir, pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    skipped = 0
    errors: list[str] = []

    with fitz.open(pdf_path) as doc:
        page_count = doc.page_count
        digits = max(4, len(str(page_count)))
        for index, page in enumerate(doc, start=1):
            out_path = out_dir / f"page_{index:0{digits}d}.png"
            if out_path.exists() and not overwrite:
                skipped += 1
                continue
            try:
                pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                pixmap.save(out_path)
                rendered += 1
            except Exception as exc:  # keep batch conversion moving
                errors.append(f"page {index}: {exc}")

    return {
        "pdf_path": pdf_path.as_posix(),
        "output_dir": out_dir.as_posix(),
        "page_count": page_count,
        "rendered": rendered,
        "skipped": skipped,
        "errors": errors,
    }


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    pdfs = iter_pdfs(
        input_dir,
        start_dir=args.start_dir,
        stop_after_dir=args.stop_after_dir,
    )
    if args.limit is not None:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        raise ValueError(f"No PDF files found under {input_dir}")

    if args.dry_run:
        try:
            import fitz
        except ImportError as exc:
            raise ImportError("PyMuPDF is required. Install package: pymupdf") from exc
        total_pages = 0
        for pdf_path in pdfs:
            with fitz.open(pdf_path) as doc:
                page_count = doc.page_count
            total_pages += page_count
            print(
                f"{pdf_path.relative_to(input_dir)} -> "
                f"{output_folder(input_dir, output_dir, pdf_path).relative_to(output_dir)} "
                f"({page_count} pages)"
            )
        print(f"[DRY RUN] PDFs: {len(pdfs)}, pages: {total_pages}, dpi: {args.dpi}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    total_rendered = 0
    total_skipped = 0
    total_errors = 0

    for pdf_index, pdf_path in enumerate(pdfs, start=1):
        print(f"[{pdf_index}/{len(pdfs)}] {pdf_path.relative_to(input_dir)}", flush=True)
        result = render_pdf(
            input_dir=input_dir,
            output_dir=output_dir,
            pdf_path=pdf_path,
            dpi=args.dpi,
            overwrite=args.overwrite,
        )
        manifest.append(result)
        total_rendered += int(result["rendered"])
        total_skipped += int(result["skipped"])
        total_errors += len(result["errors"])
        print(
            f"  pages={result['page_count']} rendered={result['rendered']} "
            f"skipped={result['skipped']} errors={len(result['errors'])}",
            flush=True,
        )

    manifest_path = output_dir / "pdf_to_png_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "input_dir": input_dir.as_posix(),
                "output_dir": output_dir.as_posix(),
                "dpi": args.dpi,
                "pdf_count": len(pdfs),
                "rendered": total_rendered,
                "skipped": total_skipped,
                "error_count": total_errors,
                "files": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] manifest: {manifest_path}")
    print(f"[OK] rendered={total_rendered} skipped={total_skipped} errors={total_errors}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
