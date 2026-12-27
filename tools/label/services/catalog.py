from __future__ import annotations

import re
from pathlib import Path

from tools.label.services.constants import DATASET_NAME, IMAGE_SUFFIXES, SPLIT_ORDER, is_color_image_name

_CATALOG: Path = Path("dataset/")
_DEFAULT_ID: str = ""


def get_catalog() -> Path:
    return _CATALOG


def get_default_dataset_id() -> str:
    return _DEFAULT_ID


def set_catalog(catalog: Path, default_id: str) -> None:
    global _CATALOG, _DEFAULT_ID
    _CATALOG = catalog.resolve()
    _DEFAULT_ID = default_id


def is_dataset(path: Path) -> bool:
    return (path / "images").is_dir() and (path / "labels").is_dir()


def discover_datasets(catalog: Path) -> list[Path]:
    found: list[Path] = []
    skip = {"images", "labels", "depths", "preview", "annotations"}

    def walk(path: Path, depth: int) -> None:
        if is_dataset(path):
            found.append(path)
            return
        if depth <= 0 or not path.is_dir():
            return
        try:
            children = sorted(path.iterdir(), key=lambda item: item.name)
        except OSError:
            return
        for child in children:
            if not child.is_dir():
                continue
            name = child.name
            if name.startswith(".") or name.startswith("#") or name.startswith("@") or name in skip:
                continue
            walk(child, depth - 1)

    catalog = catalog.resolve()
    if is_dataset(catalog):
        return [catalog]
    walk(catalog, 2)
    return found


def dataset_id(path: Path) -> str:
    return path.resolve().relative_to(_CATALOG.resolve()).as_posix()


def resolve_dataset(dataset_id_value: str | None) -> Path:
    if dataset_id_value is None or str(dataset_id_value).strip() == "":
        dataset_id_value = _DEFAULT_ID
    raw = str(dataset_id_value).strip().replace("\\", "/")
    if raw.startswith("/") or any(part in {"", ".", ".."} for part in raw.split("/")):
        raise ValueError("dataset")
    path = (_CATALOG / raw).resolve()
    catalog = _CATALOG.resolve()
    if path != catalog and catalog not in path.parents:
        raise ValueError("dataset")
    if not is_dataset(path):
        raise ValueError("dataset")
    return path


def configure_catalog(root: Path, dataset: str | None) -> list[Path]:
    """设置扫描根目录与默认数据集 ID，返回发现的数据集列表。"""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在: {root}")
    if is_dataset(root):
        catalog = root.parent
        preferred = root.relative_to(catalog).as_posix()
    else:
        catalog = root
        preferred = dataset
    found = discover_datasets(catalog)
    if not found:
        raise FileNotFoundError(f"没有找到带 images/ 和 labels/ 的数据集: {catalog}")
    ids = [path.resolve().relative_to(catalog.resolve()).as_posix() for path in found]
    if dataset and dataset in ids:
        default_id = dataset
    elif preferred in ids:
        default_id = preferred
    else:
        default_id = ids[0]
    set_catalog(catalog, default_id)
    return found


def bootstrap_from_env() -> list[Path] | None:
    """若设置了 LABEL_CATALOG，在 uvicorn 直接启动时初始化目录。"""
    import os

    raw = os.environ.get("LABEL_CATALOG")
    if not raw:
        return None
    root = Path(raw)
    if not root.is_dir():
        return None
    dataset = os.environ.get("LABEL_DEFAULT_DATASET")
    return configure_catalog(root, dataset)


def list_splits(root: Path) -> list[str]:
    images = root / "images"
    if not images.is_dir():
        return ["train"]
    names = []
    for child in images.iterdir():
        if child.is_dir() and not child.name.startswith(".") and not child.name.startswith("@"):
            names.append(child.name)
    names.sort(key=lambda name: (SPLIT_ORDER.get(name, 9), name))
    return names or ["train"]


def dataset_records() -> list[dict]:
    records = []
    catalog = _CATALOG.resolve()
    for path in discover_datasets(catalog):
        group = path.parent.name if path.parent.resolve() != catalog else catalog.name
        records.append(
            {
                "id": dataset_id(path),
                "name": path.name,
                "group": group,
                "splits": list_splits(path),
            }
        )
    return records


def image_dir(root: Path, split: str) -> Path:
    if not split or "/" in split or "\\" in split or split in {".", ".."} or split.startswith("."):
        raise ValueError("split")
    path = root / "images" / split
    if not path.is_dir():
        raise ValueError("split")
    return path


def image_file(root: Path, split: str, name: str) -> Path:
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("name")
    if not is_color_image_name(name):
        raise ValueError("name")
    path = image_dir(root, split) / name
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        raise ValueError("name")
    return path


def label_path(root: Path, split: str, name: str) -> Path:
    image = image_file(root, split, name)
    return root / "labels" / split / f"{image.stem}.txt"


def _names_from_yaml_text(text: str) -> dict[int, str]:
    """Parse ``names`` from a YOLO ``data.yaml`` (dict, list, or indented map lines)."""
    try:
        import yaml
    except ImportError:
        yaml = None  # type: ignore[assignment]

    if yaml is not None:
        try:
            data = yaml.safe_load(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            raw = data.get("names")
            if isinstance(raw, dict):
                return {int(key): str(value) for key, value in raw.items()}
            if isinstance(raw, list):
                return {index: str(value) for index, value in enumerate(raw)}

    names: dict[int, str] = {}
    in_names = False
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^names:\s*$", stripped):
            in_names = True
            continue
        if not in_names:
            continue
        matched = re.match(r"^\s*(\d+)\s*:\s*([A-Za-z0-9_]+)\s*$", line)
        if matched:
            names[int(matched.group(1))] = matched.group(2)
            continue
        matched = re.match(r"^\s*-\s*([A-Za-z0-9_]+)\s*$", line)
        if matched:
            names[len(names)] = matched.group(1)
            continue
        if stripped and not line[:1].isspace():
            break
    return names


def load_names(root: Path) -> dict[int, str]:
    """Return class id → name for the editor; per-dataset ``data.yaml`` when present."""
    from tools.label.services.constants import CLASS_NAMES

    yaml_path = root / "data.yaml"
    if yaml_path.is_file():
        parsed = _names_from_yaml_text(yaml_path.read_text())
        if parsed:
            return parsed
    return dict(CLASS_NAMES)