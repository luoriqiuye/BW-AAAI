from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from utils.dataset import ClipInfo, GTObject, build_object_tracks, count_frames


@dataclass
class ManualEvalRecord:
    clip_id: str
    frame_index: int
    object_id: str
    present: bool
    matched_category: str | None = None


def read_manual_eval_csv(path: Path | None) -> dict[tuple[str, int, str], ManualEvalRecord]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"manual eval csv not found: {path}")

    records: dict[tuple[str, int, str], ManualEvalRecord] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"clip_id", "frame_index", "object_id", "present", "matched_category"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"{path} must contain columns: "
                "clip_id,frame_index,object_id,present,matched_category"
            )
        for row in reader:
            clip_id = (row.get("clip_id") or "").strip()
            object_id = (row.get("object_id") or "").strip()
            if not clip_id or not object_id:
                continue
            frame_index = int(row["frame_index"])
            present = str(row.get("present") or "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
            }
            matched_category = (row.get("matched_category") or "").strip() or None
            records[(clip_id, frame_index, object_id)] = ManualEvalRecord(
                clip_id=clip_id,
                frame_index=frame_index,
                object_id=object_id,
                present=present,
                matched_category=matched_category,
            )
    return records


def judge_object_presence_stub(gt_object: GTObject, present: bool = True) -> bool:
    return present


def compute_object_metrics(
    clips: list[ClipInfo],
    manual_records: dict[tuple[str, int, str], ManualEvalRecord],
    presence_mode: str = "manual_csv",
    stub_present: bool = True,
) -> list[dict[str, object]]:
    if presence_mode not in {"manual_csv", "stub"}:
        raise ValueError("presence_mode must be 'manual_csv' or 'stub'")

    rows: list[dict[str, object]] = []
    tracks = build_object_tracks(clips)

    for clip_id, clip_tracks in tracks.items():
        for object_id, objects in clip_tracks.items():
            expected_frames = len(objects)
            preserved_frames = 0
            correct_category_frames = 0
            gt_categories = sorted({obj.category for obj in objects})
            main_category = objects[0].category if objects else None

            for obj in objects:
                if presence_mode == "stub":
                    present = judge_object_presence_stub(obj, present=stub_present)
                    matched_category = obj.category if present else None
                else:
                    record = manual_records.get((clip_id, obj.frame_index, object_id))
                    present = bool(record.present) if record else False
                    matched_category = record.matched_category if record else None

                if present:
                    preserved_frames += 1
                    if matched_category == obj.category:
                        correct_category_frames += 1

            epr = preserved_frames / expected_frames if expected_frames else None
            ccr = (
                correct_category_frames / preserved_frames
                if preserved_frames > 0
                else None
            )

            rows.append(
                {
                    "clip_id": clip_id,
                    "object_id": object_id,
                    "category": main_category,
                    "all_gt_categories": "|".join(gt_categories),
                    "expected_frames": expected_frames,
                    "preserved_frames": preserved_frames,
                    "correct_category_frames": correct_category_frames,
                    "epr": epr,
                    "ccr": ccr,
                }
            )
    return rows


def compute_clip_metrics(object_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_clip: dict[str, list[dict[str, object]]] = {}
    for row in object_rows:
        by_clip.setdefault(str(row["clip_id"]), []).append(row)

    clip_rows: list[dict[str, object]] = []
    for clip_id, rows in sorted(by_clip.items()):
        eprs = [float(row["epr"]) for row in rows if row["epr"] is not None]
        ccrs = [float(row["ccr"]) for row in rows if row["ccr"] is not None]
        clip_rows.append(
            {
                "clip_id": clip_id,
                "num_objects": len(rows),
                "mean_epr": mean(eprs) if eprs else None,
                "mean_ccr": mean(ccrs) if ccrs else None,
            }
        )
    return clip_rows


def compute_summary(
    clips: list[ClipInfo],
    object_rows: list[dict[str, object]],
    clip_rows: list[dict[str, object]],
) -> dict[str, object]:
    eprs = [float(row["epr"]) for row in object_rows if row["epr"] is not None]
    ccrs = [float(row["ccr"]) for row in object_rows if row["ccr"] is not None]
    return {
        "mean_epr": mean(eprs) if eprs else None,
        "mean_ccr": mean(ccrs) if ccrs else None,
        "num_clips": len(clip_rows),
        "num_objects": len(object_rows),
        "num_frames": count_frames(clips),
    }

