from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ========= 你只需要改这里 =========
CLIP_META_PATH = Path("dataset_v0.1/clip_meta.json")
# =================================


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def update_processed_json(json_path: Path, clip_id: str, frame_index: int) -> str:
    if not json_path.exists():
        return "missing_json"

    data = load_json(json_path)
    data["clip_id"] = clip_id
    data["frame_index"] = frame_index
    save_json(data, json_path)

    return "ok"


def main() -> None:
    if not CLIP_META_PATH.exists():
        raise FileNotFoundError(f"clip_meta not found: {CLIP_META_PATH}")

    clip_meta = load_json(CLIP_META_PATH)
    ok_count = 0
    missing_count = 0

    for clip in clip_meta.get("clips", []):
        clip_id = clip["clip_id"]

        for frame in clip.get("frames", []):
            frame_index = frame["frame_index"]
            json_path = Path(frame["json_path"])

            status = update_processed_json(json_path, clip_id, frame_index)
            if status == "ok":
                ok_count += 1
                print(f"[OK] {json_path.name}: {clip_id}, frame_index={frame_index}")
            else:
                missing_count += 1
                print(f"[WARN] json not found: {json_path}")

    print(f"\n完成: ok={ok_count}, missing_json={missing_count}")


if __name__ == "__main__":
    main()
