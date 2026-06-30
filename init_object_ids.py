from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ========= 你只需要改这里 =========
CLIP_META_PATH = Path("dataset_v0.1/clip_meta.json")
OVERWRITE_EXISTING = False
# =================================


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_object_id(clip_id: str, frame_index: int, instance_index: int) -> str:
    return f"{clip_id}_f{frame_index:03d}_obj{instance_index:03d}"


def update_objects(json_path: Path, clip_id: str, frame_index: int) -> tuple[int, int]:
    data = load_json(json_path)
    objects = data.get("objects", [])
    changed_count = 0
    kept_count = 0

    for fallback_index, obj in enumerate(objects, start=1):
        instance_index = obj.get("instance_index") or fallback_index
        existing_object_id = obj.get("object_id")

        if existing_object_id and not OVERWRITE_EXISTING:
            kept_count += 1
            continue

        obj["object_id"] = make_object_id(clip_id, frame_index, instance_index)
        changed_count += 1

    save_json(data, json_path)
    return changed_count, kept_count


def main() -> None:
    if not CLIP_META_PATH.exists():
        raise FileNotFoundError(f"clip_meta not found: {CLIP_META_PATH}")

    clip_meta = load_json(CLIP_META_PATH)
    total_changed = 0
    total_kept = 0
    missing_count = 0

    for clip in clip_meta.get("clips", []):
        clip_id = clip["clip_id"]

        for frame in clip.get("frames", []):
            frame_index = frame["frame_index"]
            json_path = Path(frame["json_path"])

            if not json_path.exists():
                missing_count += 1
                print(f"[WARN] json not found: {json_path}")
                continue

            changed_count, kept_count = update_objects(json_path, clip_id, frame_index)
            total_changed += changed_count
            total_kept += kept_count
            print(f"[OK] {json_path.name}: changed={changed_count}, kept={kept_count}")

    print(
        f"\n完成: changed={total_changed}, kept={total_kept}, "
        f"missing_json={missing_count}"
    )


if __name__ == "__main__":
    main()
