from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ========= 你只需要改这里 =========
PROCESSED_DIR = Path("dataset_v0.1/annotations_processed")
LABEL_TO_OBJECT_ID = {
    "zuodian": "global_zuodian_001",
    "kuabao": "global_kuabao_001",
    "tiangou": "global_tiangou_001",
    "shuirenju": "global_shuirenju_001",
    "buxing": "global_buxing_001",
}
# =================================


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def object_label(obj: dict[str, Any]) -> str | None:
    return obj.get("category") or obj.get("raw_category")


def main() -> None:
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"processed dir not found: {PROCESSED_DIR}")

    changed_by_label = {label: 0 for label in LABEL_TO_OBJECT_ID}
    changed_files = 0

    for json_path in sorted(PROCESSED_DIR.glob("*.json")):
        data = load_json(json_path)
        file_changed = False

        for obj in data.get("objects", []):
            label = object_label(obj)
            stable_object_id = LABEL_TO_OBJECT_ID.get(label)
            if stable_object_id is None:
                continue

            if obj.get("object_id") == stable_object_id:
                continue

            obj["object_id"] = stable_object_id
            changed_by_label[label] += 1
            file_changed = True

        if file_changed:
            save_json(data, json_path)
            changed_files += 1
            print(f"[OK] {json_path.name}")

    print("\n完成:")
    print(f"  changed_files={changed_files}")
    for label, count in changed_by_label.items():
        print(f"  {label}={count} -> {LABEL_TO_OBJECT_ID[label]}")


if __name__ == "__main__":
    main()
