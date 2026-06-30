from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.io import read_json


@dataclass
class GTObject:
    clip_id: str
    frame_index: int
    object_id: str
    category: str
    raw_category: str | None = None
    instance_index: int | None = None
    bbox: list[float] | None = None
    polygon: list[list[float]] | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    visibility: Any = None


@dataclass
class FrameInfo:
    clip_id: str
    frame_index: int
    image_name: str | None = None
    json_name: str | None = None
    image_path: str | None = None
    json_path: str | None = None
    image_exists: bool | None = None
    json_exists: bool | None = None
    objects: list[GTObject] = field(default_factory=list)


@dataclass
class ClipInfo:
    clip_id: str
    clip_index: int | None = None
    frame_count: int = 0
    frames: list[FrameInfo] = field(default_factory=list)


def load_clips_meta(clips_meta_path: Path) -> list[ClipInfo]:
    data = read_json(clips_meta_path)
    clips: list[ClipInfo] = []
    for clip_data in data.get("clips", []):
        clip_id = clip_data["clip_id"]
        frames: list[FrameInfo] = []
        for frame_data in clip_data.get("frames", []):
            frames.append(
                FrameInfo(
                    clip_id=clip_id,
                    frame_index=int(frame_data["frame_index"]),
                    image_name=frame_data.get("image_name"),
                    json_name=frame_data.get("json_name"),
                    image_path=frame_data.get("image_path"),
                    json_path=frame_data.get("json_path"),
                    image_exists=frame_data.get("image_exists"),
                    json_exists=frame_data.get("json_exists"),
                )
            )
        clips.append(
            ClipInfo(
                clip_id=clip_id,
                clip_index=clip_data.get("clip_index"),
                frame_count=int(clip_data.get("frame_count", len(frames))),
                frames=frames,
            )
        )
    return clips


def _annotation_path_for_frame(
    frame: FrameInfo,
    annotations_dir: Path,
    dataset_dir: Path,
) -> Path | None:
    candidates: list[Path] = []
    if frame.json_name:
        candidates.append(annotations_dir / frame.json_name)
    if frame.json_path:
        raw = Path(frame.json_path)
        candidates.append(raw)
        candidates.append(dataset_dir.parent / raw)
        candidates.append(dataset_dir / raw.name)
        candidates.append(annotations_dir / raw.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_annotations_for_clips(
    clips: list[ClipInfo],
    annotations_dir: Path,
    dataset_dir: Path,
    strict: bool = False,
) -> list[ClipInfo]:
    for clip in clips:
        for frame in clip.frames:
            path = _annotation_path_for_frame(frame, annotations_dir, dataset_dir)
            if path is None:
                if strict:
                    raise FileNotFoundError(
                        f"Annotation JSON not found for {clip.clip_id} frame {frame.frame_index}"
                    )
                continue

            data = read_json(path)
            clip_id = data.get("clip_id") or frame.clip_id
            frame_index = int(data.get("frame_index") or frame.frame_index)
            objects: list[GTObject] = []
            for i, obj in enumerate(data.get("objects", []), start=1):
                category = str(obj.get("category") or obj.get("raw_category") or "unknown")
                object_id = str(
                    obj.get("object_id")
                    or f"{clip_id}__frame_{frame_index}__obj_{i}"
                )
                objects.append(
                    GTObject(
                        clip_id=clip_id,
                        frame_index=frame_index,
                        object_id=object_id,
                        category=category,
                        raw_category=obj.get("raw_category"),
                        instance_index=obj.get("instance_index"),
                        bbox=obj.get("bbox"),
                        polygon=obj.get("polygon"),
                        attributes=obj.get("attributes") or {},
                        visibility=obj.get("visibility"),
                    )
                )
            frame.objects = objects
    return clips


def build_object_tracks(clips: list[ClipInfo]) -> dict[str, dict[str, list[GTObject]]]:
    tracks: dict[str, dict[str, list[GTObject]]] = {}
    for clip in clips:
        clip_tracks = tracks.setdefault(clip.clip_id, {})
        for frame in clip.frames:
            for obj in frame.objects:
                clip_tracks.setdefault(obj.object_id, []).append(obj)

    for clip_tracks in tracks.values():
        for objects in clip_tracks.values():
            objects.sort(key=lambda o: o.frame_index)
    return tracks


def count_frames(clips: list[ClipInfo]) -> int:
    return sum(len(clip.frames) for clip in clips)

