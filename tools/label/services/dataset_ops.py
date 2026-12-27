from __future__ import annotations

import shutil
from pathlib import Path

from tools.label.services.catalog import (
    get_catalog,
    image_file,
    is_dataset,
    label_path,
    resolve_dataset,
)
from tools.label.services.constants import CLASS_NAMES, DATASET_NAME
from tools.label.services.image_index import invalidate_dataset_indexes
from tools.label.services.v2_attrs import v2_attr_path


def write_data_yaml(root: Path) -> None:
    lines = [
        f"path: {root.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    lines.extend(f"  {class_id}: {name}" for class_id, name in sorted(CLASS_NAMES.items()))
    root.joinpath("data.yaml").write_text("\n".join(lines) + "\n")


def _safe_dataset_name(name: str) -> str:
    cleaned = str(name).strip()
    if not DATASET_NAME.fullmatch(cleaned):
        raise ValueError("数据集名只能包含字母、数字、点、下划线和短横线")
    return cleaned


def _skip_part(part: str) -> bool:
    return part.startswith("@") or part.startswith(".") or part in {"preview", "depths"}


def _copy_filtered(source: Path, target: Path) -> None:
    if not source.is_dir():
        return
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        if any(_skip_part(part) for part in relative.parts):
            continue
        if item.suffix == ".cache":
            continue
        destination = target / relative
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)


def copy_dataset(source_id: str, new_name: str) -> str:
    source = resolve_dataset(source_id)
    name = _safe_dataset_name(new_name)
    catalog = get_catalog().resolve()
    target = catalog / name
    if target.exists():
        raise ValueError("数据集已存在")
    if target.resolve().parent != catalog:
        raise ValueError("dataset")
    target.mkdir(parents=True)
    try:
        for folder in ("images", "labels", "annotations", "v2_attrs"):
            _copy_filtered(source / folder, target / folder)
        write_data_yaml(target)
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    if not is_dataset(target):
        shutil.rmtree(target, ignore_errors=True)
        raise ValueError("源数据集没有可复制的 images/labels")
    invalidate_dataset_indexes(target)
    return name


def _sample_names(raw: list) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("没有选择图片")
    if len(raw) > 20000:
        raise ValueError("一次最多处理 20000 张")
    names = []
    for item in raw:
        name = str(item)
        if "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("name")
        names.append(name)
    return names


def pick_samples(source_id: str, split: str, names: list[str], target_id: str, target_split: str) -> dict:
    source = resolve_dataset(source_id)
    target_split = str(target_split).strip() or split
    if "/" in target_split or "\\" in target_split or target_split in {".", ".."} or target_split.startswith("."):
        raise ValueError("split")
    catalog = get_catalog().resolve()
    target_name = _safe_dataset_name(target_id) if not (catalog / str(target_id)).exists() else None
    if target_name is not None:
        target = catalog / target_name
        target.mkdir(parents=True)
        created = True
    else:
        target = resolve_dataset(target_id)
        created = False
        target_name = target.resolve().relative_to(catalog).as_posix()
    if source.resolve() == target.resolve() and split == target_split:
        raise ValueError("目标就是当前划分")
    names = _sample_names(names)
    copied: list[str] = []
    skipped: list[str] = []
    try:
        for name in names:
            image = image_file(source, split, name)
            destination_image = target / "images" / target_split / image.name
            if destination_image.exists():
                skipped.append(image.name)
                continue
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination_image)
            label = label_path(source, split, image.name)
            destination_label = target / "labels" / target_split / f"{image.stem}.txt"
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            if label.is_file():
                shutil.copy2(label, destination_label)
            else:
                destination_label.write_text("")
            src_v2 = v2_attr_path(source, split, image.name)
            if src_v2.is_file():
                dst_v2 = v2_attr_path(target, target_split, image.name)
                dst_v2.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_v2, dst_v2)
            copied.append(image.name)
        if created or not (target / "data.yaml").is_file():
            write_data_yaml(target)
    except Exception:
        if created:
            shutil.rmtree(target, ignore_errors=True)
        raise
    invalidate_dataset_indexes(source)
    invalidate_dataset_indexes(target)
    return {"target": target_name, "split": target_split, "copied": copied, "skipped": skipped}


def remove_samples(dataset: str, split: str, names: list[str]) -> dict:
    root = resolve_dataset(dataset)
    names = _sample_names(names)
    deleted = []
    for name in names:
        image = image_file(root, split, name)
        label = label_path(root, split, image.name)
        image.unlink()
        if label.is_file():
            label.unlink()
        src_v2 = v2_attr_path(root, split, image.name)
        if src_v2.is_file():
            src_v2.unlink()
        deleted.append(image.name)
    invalidate_dataset_indexes(root)
    return {"deleted": deleted}