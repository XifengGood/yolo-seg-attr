from __future__ import annotations

from pathlib import Path

from tools.label.instances import format_label, make_object, parse_label
from tools.label.services.catalog import label_path
from tools.label.services.coco_attrs import merge_coco_attributes
from tools.label.services.v2_attrs import (
    has_v2_attrs,
    merge_v2_attributes,
    normalize_v2,
    write_v2_attributes,
)


def read_objects(root: Path, split: str, name: str) -> list[dict]:
    path = label_path(root, split, name)
    if not path.is_file():
        return []
    objects = parse_label(path.read_text(encoding="utf-8"))
    if has_v2_attrs(root):
        return merge_v2_attributes(root, split, name, objects)
    return merge_coco_attributes(root, split, name, objects)


def parse_objects(payload: dict, names: dict[int, str]) -> list[dict]:
    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, list):
        raise ValueError("objects")
    objects = []
    for item in raw_objects:
        class_id = int(item["cls"])
        max_cls = max(names.keys()) if names else 11
        if class_id < 0 or class_id > max_cls:
            raise ValueError("cls")
        occ = item.get("occ")
        broken = item["broken"] if "broken" in item else None
        roll = item["roll"] if "roll" in item else None
        obj = make_object(
            class_id,
            item["points"],
            item.get("id"),
            occ=occ,
            broken=broken,
            roll=roll,
        )
        if "v2" in item and item["v2"] is not None:
            obj["v2"] = normalize_v2(item["v2"])
        objects.append(obj)
    return objects


def write_label(root: Path, split: str, name: str, objects: list[dict]) -> None:
    path = label_path(root, split, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(format_label(objects), encoding="utf-8")
    temporary.replace(path)
    if has_v2_attrs(root):
        write_v2_attributes(root, split, name, objects)
    from tools.label.services.image_index import invalidate_split_index

    invalidate_split_index(root, split)