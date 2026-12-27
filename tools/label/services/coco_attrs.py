from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


def _split_title(split: str) -> str:
    return str(split).strip()[:1].upper() + str(split).strip()[1:].lower()


def _is_coco_instances(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "images" in data and "annotations" in data


def find_instances_json(root: Path, split: str) -> Path | None:
    """查找 COCO instances JSON（``instances_<Split>.json`` 或目录内唯一的标注 JSON）。"""
    ann_dir = root / "annotations"
    if not ann_dir.is_dir():
        return None
    candidates = [
        ann_dir / f"instances_{split}.json",
        ann_dir / f"instances_{_split_title(split)}.json",
        ann_dir / f"instances_{split.upper()}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    prefix = f"instances_{split}"
    for path in sorted(ann_dir.glob("instances_*.json")):
        if path.stem.lower().startswith(prefix.lower()):
            return path
    any_instances = sorted(ann_dir.glob("instances_*.json"))
    if any_instances:
        return any_instances[0]
    coco_like = [path for path in sorted(ann_dir.glob("*.json")) if _is_coco_instances(path)]
    if len(coco_like) == 1:
        return coco_like[0]
    if len(coco_like) > 1:
        return max(coco_like, key=lambda path: path.stat().st_size)
    return None


@lru_cache(maxsize=16)
def _load_coco_index(coco_path: str) -> tuple[dict[str, list[dict[str, bool]]], tuple[str, ...]]:
    data = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    id_to_name = {int(item["id"]): str(item["file_name"]) for item in data.get("images", [])}
    by_file: dict[str, list[dict[str, bool]]] = {}
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", False):
            continue
        file_name = id_to_name.get(int(ann["image_id"]))
        if not file_name:
            continue
        attrs = ann.get("attributes") or {}
        by_file.setdefault(file_name, []).append(
            {
                "broken": bool(attrs.get("broken")),
                "roll": bool(attrs.get("roll")),
            }
        )
    keys: set[str] = set()
    for items in by_file.values():
        for row in items:
            keys.update(row.keys())
    return by_file, tuple(sorted(keys))


def coco_attribute_keys(root: Path, split: str) -> tuple[str, ...]:
    path = find_instances_json(root, split)
    if not path:
        return ()
    _, keys = _load_coco_index(str(path.resolve()))
    return keys


def merge_coco_attributes(
    root: Path,
    split: str,
    image_name: str,
    objects: list[dict],
) -> list[dict]:
    """若标签行未带 ``broken``/``roll``，按 COCO 中同图实例顺序补齐。"""
    path = find_instances_json(root, split)
    if not path or not objects:
        return objects
    by_file, _ = _load_coco_index(str(path.resolve()))
    rows = by_file.get(image_name)
    if not rows or len(rows) != len(objects):
        return objects
    merged: list[dict] = []
    for obj, attrs in zip(objects, rows):
        row = dict(obj)
        if "broken" not in row:
            row["broken"] = attrs["broken"]
        if "roll" not in row:
            row["roll"] = attrs["roll"]
        merged.append(row)
    return merged


def invalidate_coco_cache() -> None:
    _load_coco_index.cache_clear()