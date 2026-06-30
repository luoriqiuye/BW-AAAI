from __future__ import annotations

import json
import csv
import shutil
from pathlib import Path
from typing import Any


# ========= 你只需要改这里 =========
RAW_ROOT = Path("哆啦A梦")
RAW_DIRS = [RAW_ROOT / f"Clip_{idx:03d}" for idx in range(1, 21)]
OUT_DIR = Path("dataset_v0.1")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
# =================================


def compute_bbox(points: list[list[float]]) -> list[float]:
    """
    根据 polygon 点集计算 bbox: [xmin, ymin, xmax, ymax]
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def load_json(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def find_image_for_json(json_path: Path, image_map: dict[str, Path]) -> Path | None:
    """
    通过 stem 同名匹配图片
    例如: 坐垫1.json -> 坐垫1.png
    """
    return image_map.get(json_path.stem)


def output_name(raw_dir: Path, path: Path) -> str:
    return f"{raw_dir.name}__{path.name}"


def build_processed_annotation(raw_ann: dict[str, Any], image_name: str) -> dict[str, Any]:
    """
    把原始 Labelme/CVAT 风格 json 转成更适合后续处理的 processed json
    不统一 category，直接保留原始 label
    """
    processed_objects = []

    for idx, shape in enumerate(raw_ann.get("shapes", []), start=1):
        label = shape.get("label")
        points = shape.get("points", [])
        shape_type = shape.get("shape_type", None)

        if not points:
            continue

        obj = {
            "object_id": None,          # 以后你手工补跨帧 ID
            "instance_index": idx,      # 当前图片内实例编号
            "category": label,          # 暂时不统一类别
            "raw_category": label,
            "shape_type": shape_type,
            "polygon": points if shape_type == "polygon" else None,
            "bbox": compute_bbox(points),
            "attributes": {},
            "visibility": None
        }
        processed_objects.append(obj)

    processed = {
        "image_id": Path(image_name).stem,
        "image_path": image_name,
        "width": raw_ann.get("imageWidth"),
        "height": raw_ann.get("imageHeight"),
        "objects": processed_objects
    }
    return processed


def main() -> None:
    images_dir = OUT_DIR / "images"
    raw_ann_dir = OUT_DIR / "annotations_raw"
    processed_dir = OUT_DIR / "annotations_processed"
    index_csv = OUT_DIR / "index.csv"

    images_dir.mkdir(parents=True, exist_ok=True)
    raw_ann_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for raw_dir in RAW_DIRS:
        if not raw_dir.exists():
            print(f"[WARN] raw dir not found: {raw_dir}")
            continue

        # 建立图片 stem -> path 映射
        image_map: dict[str, Path] = {}
        for p in raw_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                image_map[p.stem] = p

        json_files = sorted([p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"])

        for json_path in json_files:
            image_path = find_image_for_json(json_path, image_map)

            if image_path is None:
                print(f"[WARN] 没找到对应图片: {raw_dir.name}/{json_path.name}")
                rows.append({
                    "clip": raw_dir.name,
                    "base_name": json_path.stem,
                    "image_name": "",
                    "json_name": output_name(raw_dir, json_path),
                    "status": "missing_image"
                })
                continue

            image_out_name = output_name(raw_dir, image_path)
            json_out_name = output_name(raw_dir, json_path)

            try:
                raw_ann = load_json(json_path)
            except Exception as e:
                print(f"[ERROR] 读取失败: {raw_dir.name}/{json_path.name} -> {e}")
                rows.append({
                    "clip": raw_dir.name,
                    "base_name": json_path.stem,
                    "image_name": image_out_name,
                    "json_name": json_out_name,
                    "status": f"json_error: {e}"
                })
                continue

            # 复制原图和原始 json
            shutil.copy2(image_path, images_dir / image_out_name)
            shutil.copy2(json_path, raw_ann_dir / json_out_name)

            # 生成 processed json
            processed_ann = build_processed_annotation(raw_ann, image_out_name)
            save_json(processed_ann, processed_dir / json_out_name)

            rows.append({
                "clip": raw_dir.name,
                "base_name": json_path.stem,
                "image_name": image_out_name,
                "json_name": json_out_name,
                "status": "ok"
            })

            print(f"[OK] {raw_dir.name}/{json_path.name} <-> {image_path.name}")

    # 写 index.csv
    with index_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["clip", "base_name", "image_name", "json_name", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n整理完成，输出目录: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
