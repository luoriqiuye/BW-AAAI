from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ========= 你只需要改这里 =========
OUT_DIR = Path("dataset_v0.1")
PROCESSED_DIR = OUT_DIR / "annotations_processed"
IMAGES_DIR = OUT_DIR / "images"
CLIP_META_PATH = OUT_DIR / "clip_meta.json"
# =================================


CLIP_FILE_RE = re.compile(r"^(Clip_\d{3})__(.+)\.json$", re.IGNORECASE)
TRAILING_NUMBER_RE = re.compile(r"(\d+)$")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_processed_name(path: Path) -> tuple[str, str] | None:
    match = CLIP_FILE_RE.match(path.name)
    if not match:
        return None
    return match.group(1), match.group(2)


def frame_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    base_name = item["base_name"]
    match = TRAILING_NUMBER_RE.search(base_name)
    if match:
        return 0, int(match.group(1)), base_name
    return 1, 0, base_name


def collect_frames() -> dict[str, list[dict[str, Any]]]:
    clips: dict[str, list[dict[str, Any]]] = {}

    for json_path in sorted(PROCESSED_DIR.glob("*.json")):
        parsed = parse_processed_name(json_path)
        if parsed is None:
            print(f"[WARN] 跳过不符合命名规则的文件: {json_path.name}")
            continue

        clip_id, base_name = parsed
        image_name = f"{json_path.stem}.png"
        image_path = IMAGES_DIR / image_name

        clips.setdefault(clip_id, []).append({
            "base_name": base_name,
            "json_name": json_path.name,
            "image_name": image_name,
            "json_path": json_path,
            "image_path": image_path,
            "json_exists": json_path.exists(),
            "image_exists": image_path.exists(),
        })

    for frames in clips.values():
        frames.sort(key=frame_sort_key)

    return dict(sorted(clips.items()))


def patch_processed_json(frame: dict[str, Any], clip_id: str, frame_index: int) -> None:
    json_path = frame["json_path"]
    data = load_json(json_path)

    data["clip_id"] = clip_id
    data["frame_index"] = frame_index

    save_json(data, json_path)


def build_clip_meta(clips: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    meta_clips = []

    for clip_index, (clip_id, frames) in enumerate(clips.items(), start=1):
        meta_frames = []

        for frame_index, frame in enumerate(frames, start=1):
            patch_processed_json(frame, clip_id, frame_index)
            meta_frames.append({
                "frame_index": frame_index,
                "base_name": frame["base_name"],
                "image_name": frame["image_name"],
                "json_name": frame["json_name"],
                "image_path": str(frame["image_path"].as_posix()),
                "json_path": str(frame["json_path"].as_posix()),
                "image_exists": frame["image_exists"],
                "json_exists": frame["json_exists"],
            })

        meta_clips.append({
            "clip_id": clip_id,
            "clip_index": clip_index,
            "frame_count": len(meta_frames),
            "frames": meta_frames,
        })

    return {
        "dataset_dir": OUT_DIR.name,
        "processed_dir": str(PROCESSED_DIR.as_posix()),
        "image_dir": str(IMAGES_DIR.as_posix()),
        "clip_count": len(meta_clips),
        "clips": meta_clips,
    }


def main() -> None:
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"processed dir not found: {PROCESSED_DIR}")

    clips = collect_frames()
    meta = build_clip_meta(clips)
    save_json(meta, CLIP_META_PATH)

    frame_count = sum(clip["frame_count"] for clip in meta["clips"])
    print(f"[OK] 写入 {CLIP_META_PATH}")
    print(f"[OK] clips: {meta['clip_count']}, frames: {frame_count}")


if __name__ == "__main__":
    main()
