from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


PROMPT_TEMPLATE = """Create the next panel of a black-and-white Chinese lianhuanhua comic.

Style requirements:
Traditional black-and-white Chinese comic line-art, clear ink outlines, grayscale shading, hand-drawn narrative illustration style, no color, no photorealism, no 3D render, no modern manga style.

Previous panel description:
{source_caption_en}

Target panel description:
{target_caption_en}

Preserve the following recurring entities from the previous panel:
{entity_lines}

The new panel should follow the target panel description while preserving the recurring characters, objects, scene elements, and visual style from the previous panel.
Do not simply copy the previous panel. Show clear event progression.

Important:
- Do not include speech bubbles.
- Do not include printed captions.
- Do not include page borders.
- Use a clean black-and-white comic panel style.
- Keep the composition readable.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge pair/entity metadata and build generation-ready prompts."
    )
    parser.add_argument("--input_pairs", type=Path, default=Path("metadata/input_pairs.jsonl"))
    parser.add_argument("--entity_metadata", type=Path, default=Path("metadata/entity_metadata.jsonl"))
    parser.add_argument("--output_jsonl", type=Path, default=Path("metadata/generation_ready.jsonl"))
    parser.add_argument("--output_csv", type=Path, default=Path("metadata/generation_ready.csv"))
    parser.add_argument("--prompt_dir", type=Path, default=Path("metadata/generation_prompts"))
    parser.add_argument("--group_metadata_dir", type=Path, default=Path("metadata/groups"))
    parser.add_argument(
        "--write_full_prompt_files",
        action="store_true",
        help="Also write full prompt.txt files under --prompt_dir.",
    )
    parser.add_argument(
        "--write_prompts_to_source_dirs",
        action="store_true",
        help="Write edit_prompt.txt directly beside each source clip's panel images.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--include_needs_review_entities",
        action="store_true",
        help="Also include samples whose entity metadata is needs_review. Samples with usable_low_entity_count are included by default.",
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


def parse_group_and_clip(original_clip_id: str, source_image: str) -> tuple[str, str]:
    nested_match = re.match(r"^(group_\d+)__(.+)$", original_clip_id)
    if nested_match:
        return nested_match.group(1), nested_match.group(2)

    match = re.match(r"^(group_\d+)_+(clip_\d+)$", original_clip_id)
    if match:
        return match.group(1), match.group(2)

    clip_match = re.search(r"(clip_\d+)", original_clip_id)
    clip_id = clip_match.group(1) if clip_match else Path(source_image).parent.name

    group_match = re.search(r"(group_\d+)", original_clip_id)
    if not group_match:
        group_match = re.search(r"(group_\d+)", source_image)
    group_id = group_match.group(1) if group_match else "group_001"
    return group_id, clip_id


def entity_line(index: int, entity: dict[str, Any]) -> str:
    name = str(entity.get("name", "")).strip() or str(entity.get("entity_id", "")).strip()
    description = str(entity.get("description", "")).strip()
    visual_features = entity.get("visual_features", [])
    if isinstance(visual_features, list):
        features_text = "; ".join(str(item).strip() for item in visual_features if str(item).strip())
    else:
        features_text = str(visual_features).strip()
    expected_role = str(entity.get("expected_target_role", "")).strip()
    return (
        f"{index}. {name}: {description}. "
        f"Visual features: {features_text}. "
        f"Expected role in next panel: {expected_role}"
    )


def build_prompt(source_caption_en: str, target_caption_en: str, entities: list[dict[str, Any]]) -> str:
    if entities:
        entity_lines = "\n".join(entity_line(index, entity) for index, entity in enumerate(entities, 1))
    else:
        entity_lines = "None provided."
    return PROMPT_TEMPLATE.format(
        source_caption_en=source_caption_en,
        target_caption_en=target_caption_en,
        entity_lines=entity_lines,
    ).strip() + "\n"


def build_edit_prompt(target_caption_en: str, entities: list[dict[str, Any]]) -> str:
    entity_names = [
        str(entity.get("name", "")).strip()
        for entity in entities
        if str(entity.get("name", "")).strip()
    ]
    entities_text = ", ".join(entity_names[:5]) or "the recurring characters and objects"
    return (
        "Transform the reference comic panel into the next story panel. "
        f"Target scene: {target_caption_en} "
        f"Keep these shared entities recognizable: {entities_text}. "
        "Preserve black-and-white Chinese lianhuanhua ink line art. "
        "Change poses, actions, and composition to show story progression. "
        "Do not copy the source panel. No speech bubbles, printed captions, borders, color, or photorealism."
    )


def ensure_can_write(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Output file(s) already exist: {joined}. Use --overwrite to replace.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def build_records(
    pair_records: list[dict[str, Any]],
    entity_records: list[dict[str, Any]],
    prompt_dir: Path,
    include_needs_review_entities: bool = False,
    write_prompts_to_source_dirs: bool = False,
    write_full_prompt_files: bool = False,
) -> list[dict[str, Any]]:
    entities_by_sample = {record.get("sample_id", ""): record for record in entity_records}
    output_records: list[dict[str, Any]] = []

    for pair in tqdm(pair_records, desc="Building prompts"):
        sample_id = pair.get("sample_id", "")
        entity_record = entities_by_sample.get(sample_id)
        if pair.get("status") != "ready" or not entity_record:
            continue
        entity_status = entity_record.get("status")
        usable_entity_statuses = {"ready", "usable_low_entity_count"}
        if entity_status not in usable_entity_statuses and not include_needs_review_entities:
            continue

        book_name = str(pair.get("book_name", ""))
        original_clip_id = str(pair.get("clip_id", ""))
        source_image = pair.get("source_panel", {}).get("image_path", "")
        target_reference_image = pair.get("target_panel", {}).get("reference_image_path", "")
        source_caption_en = pair.get("source_panel", {}).get("caption_en", "")
        target_caption_en = pair.get("target_panel", {}).get("caption_en", "")
        persistent_entities = entity_record.get("persistent_entities", [])
        group_id, clip_id = parse_group_and_clip(original_clip_id, source_image)

        generation_prompt = build_prompt(source_caption_en, target_caption_en, persistent_entities)
        edit_prompt = build_edit_prompt(target_caption_en, persistent_entities)

        prompt_path = ""
        if write_full_prompt_files:
            prompt_folder = prompt_dir / safe_name(book_name) / safe_name(group_id) / safe_name(clip_id)
            prompt_path = (prompt_folder / "prompt.txt").as_posix()

        edit_prompt_path = ""
        if write_prompts_to_source_dirs:
            edit_prompt_path = (Path(source_image).parent / "edit_prompt.txt").as_posix()

        record = {
            "sample_id": sample_id,
            "book_name": book_name,
            "original_clip_id": original_clip_id,
            "group_id": group_id,
            "clip_id": clip_id,
            "source_image": source_image,
            "target_reference_image": target_reference_image,
            "source_caption_en": source_caption_en,
            "target_caption_en": target_caption_en,
            "persistent_entities": persistent_entities,
            "entity_status": entity_status,
            "generation_prompt": generation_prompt,
            "prompt_path": prompt_path,
            "edit_prompt": edit_prompt,
            "edit_prompt_path": edit_prompt_path,
            "sample_metadata_path": "",
            "status": "ready",
            "notes": "" if entity_status == "ready" else f"Included entity metadata with status={entity_status}: {entity_record.get('notes', '')}",
        }

        if write_full_prompt_files and prompt_path:
            prompt_file = Path(prompt_path)
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(generation_prompt, encoding="utf-8")
        if write_prompts_to_source_dirs and edit_prompt_path:
            edit_prompt_file = Path(edit_prompt_path)
            edit_prompt_file.parent.mkdir(parents=True, exist_ok=True)
            edit_prompt_file.write_text(edit_prompt + "\n", encoding="utf-8")
        output_records.append(record)

    return output_records


def write_group_metadata(records: list[dict[str, Any]], group_metadata_dir: Path) -> None:
    groups: dict[str, dict[str, Any]] = {}
    for record in records:
        source_image = Path(record["source_image"])
        group_key = f"{record['book_name']}/{record['group_id']}"
        group_path = group_metadata_dir / safe_name(record["book_name"]) / f"{safe_name(record['group_id'])}.json"
        group_record = groups.setdefault(
            group_key,
            {
                "book_name": record["book_name"],
                "group_id": record["group_id"],
                "source_group_dir": source_image.parent.parent.as_posix(),
                "group_metadata_path": group_path.as_posix(),
                "num_clips": 0,
                "clips": [],
            },
        )
        clip_record = {
            "sample_id": record["sample_id"],
            "clip_id": record["clip_id"],
            "original_clip_id": record["original_clip_id"],
            "source_image": record["source_image"],
            "target_reference_image": record["target_reference_image"],
            "source_caption_en": record["source_caption_en"],
            "target_caption_en": record["target_caption_en"],
            "persistent_entities": record.get("persistent_entities", []),
            "entity_status": record.get("entity_status", ""),
            "generation_prompt": record["generation_prompt"],
            "prompt_path": record["prompt_path"],
            "edit_prompt": record["edit_prompt"],
            "edit_prompt_path": record["edit_prompt_path"],
            "sample_metadata_path": record["sample_metadata_path"],
            "status": record["status"],
            "notes": record["notes"],
        }
        group_record["clips"].append(clip_record)

    for group_record in groups.values():
        group_record["clips"].sort(key=lambda item: item["clip_id"])
        group_record["num_clips"] = len(group_record["clips"])
        group_path = Path(group_record["group_metadata_path"])
        group_path.parent.mkdir(parents=True, exist_ok=True)
        group_path.write_text(json.dumps(group_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    rows = []
    for record in records:
        rows.append(
            {
                "sample_id": record["sample_id"],
                "book_name": record["book_name"],
                "original_clip_id": record["original_clip_id"],
                "group_id": record["group_id"],
                "clip_id": record["clip_id"],
                "source_image": record["source_image"],
                "target_reference_image": record["target_reference_image"],
                "source_caption_en": record["source_caption_en"],
                "target_caption_en": record["target_caption_en"],
                "num_entities": len(record.get("persistent_entities", [])),
                "entity_status": record.get("entity_status", ""),
                "generation_prompt": record["generation_prompt"],
                "prompt_path": record["prompt_path"],
                "edit_prompt": record["edit_prompt"],
                "edit_prompt_path": record["edit_prompt_path"],
                "sample_metadata_path": record["sample_metadata_path"],
                "status": record["status"],
                "notes": record["notes"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    ensure_can_write([args.output_jsonl, args.output_csv], args.overwrite)

    pair_records = read_jsonl(args.input_pairs)
    entity_records = read_jsonl(args.entity_metadata)
    records = build_records(
        pair_records,
        entity_records,
        args.prompt_dir,
        include_needs_review_entities=args.include_needs_review_entities,
        write_prompts_to_source_dirs=args.write_prompts_to_source_dirs,
        write_full_prompt_files=args.write_full_prompt_files,
    )

    write_jsonl(records, args.output_jsonl)
    write_csv(records, args.output_csv)
    write_group_metadata(records, args.group_metadata_dir)

    print(f"[OK] Wrote {len(records)} generation-ready records to {args.output_jsonl}")
    print(f"[OK] Wrote CSV to {args.output_csv}")
    if args.write_prompts_to_source_dirs:
        print("[OK] Saved edit prompts beside the original clip images")
    if args.write_full_prompt_files:
        print(f"[OK] Saved full prompts under {args.prompt_dir}")
    print(f"[OK] Saved group metadata under {args.group_metadata_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
