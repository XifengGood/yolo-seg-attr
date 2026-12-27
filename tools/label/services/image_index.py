from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tools.label.services.catalog import image_dir, label_path
from tools.label.services.constants import IMAGE_SUFFIXES, is_color_image_name
from tools.label.services.v2_attrs import has_v2_attrs, v2_attr_path, v2_image_summary
@dataclass
class _SplitCache:
    fingerprint: tuple
    rows: list[dict]


_SPLIT_INDEX: dict[tuple[str, str], _SplitCache] = {}


def invalidate_split_index(root: Path, split: str) -> None:
    _SPLIT_INDEX.pop((str(root.resolve()), split), None)


def invalidate_dataset_indexes(root: Path) -> None:
    resolved = str(root.resolve())
    for key in list(_SPLIT_INDEX):
        if key[0] == resolved:
            _SPLIT_INDEX.pop(key, None)


def _label_summary_fast(label_file: Path) -> tuple[int, list[int]]:
    """只统计实例数与类 id，不解析完整多边形。"""
    if not label_file.is_file() or label_file.stat().st_size == 0:
        return 0, []
    try:
        text = label_file.read_text()
    except OSError:
        return 0, []
    count = 0
    classes: list[int] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            classes.append(int(parts[0]))
        except ValueError:
            continue
        count += 1
    return count, classes


def _split_fingerprint(root: Path, split: str) -> tuple:
    folder = image_dir(root, split)
    v2_enabled = has_v2_attrs(root)
    entries: list[tuple] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        if not is_color_image_name(path.name):
            continue
        try:
            im_stat = path.stat()
        except OSError:
            continue
        label = label_path(root, split, path.name)
        if label.is_file():
            try:
                lb_stat = label.stat()
                lb_sig = (lb_stat.st_mtime_ns, lb_stat.st_size)
            except OSError:
                lb_sig = (0, 0)
        else:
            lb_sig = (0, 0)
        v2_sig = (0, 0)
        if v2_enabled:
            vp = v2_attr_path(root, split, path.name)
            if vp.is_file():
                try:
                    vs = vp.stat()
                    v2_sig = (vs.st_mtime_ns, vs.st_size)
                except OSError:
                    v2_sig = (0, 0)
        entries.append((path.name, im_stat.st_mtime_ns, im_stat.st_size, lb_sig, v2_sig))
    return tuple(entries)


def list_images(root: Path, split: str) -> list[dict]:
    """带指纹缓存的图像列表；标签仅轻量扫描。"""
    cache_key = (str(root.resolve()), split)
    fingerprint = _split_fingerprint(root, split)
    cached = _SPLIT_INDEX.get(cache_key)
    if cached is not None and cached.fingerprint == fingerprint:
        return cached.rows

    folder = image_dir(root, split)
    v2_enabled = has_v2_attrs(root)
    rows: list[dict] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        if not is_color_image_name(path.name):
            continue
        count, classes = _label_summary_fast(label_path(root, split, path.name))
        row: dict = {
            "name": path.name,
            "empty": count == 0,
            "count": count,
            "classes": classes,
        }
        if v2_enabled:
            row.update(v2_image_summary(root, split, path.name))
        rows.append(row)
    _SPLIT_INDEX[cache_key] = _SplitCache(fingerprint=fingerprint, rows=rows)
    return rows