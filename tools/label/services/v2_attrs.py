"""V2 canonical `package` + 5-attribute (+ `needs_review`) sidecar service for tools/label.

Stores per-instance attributes aligned 1:1 with `labels/<split>/<stem>.txt` inside:
  `v2_attrs/<split>/<stem>.json`

Legacy datasets without a `v2_attrs/` directory continue using COCO `broken`/`roll` untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cvat_io import (  # noqa: E402
    BOOL_ATTRS,
    MATERIAL_TYPES,
    PACKAGE_TYPES,
    SELECT_ATTRS,
    parse_bool,
    write_cvat_xml,
)
from tools.label.services.catalog import image_dir, image_file, label_path  # noqa: E402
from tools.label.services.constants import IMAGE_SUFFIXES, is_color_image_name  # noqa: E402

RARE_PACKAGE_TYPES = frozenset({"cylindrical", "irregular"})
RARE_MATERIAL_TYPES = frozenset({"foam", "vacuum", "other"})

V2_BOOL_ATTRS: tuple[str, ...] = ("occluded", "damage", "deformed", "needs_review")

V2_DEFAULTS: dict[str, Any] = {
    "package_type": "box",
    "material_type": "cardboard",
    "occluded": False,
    "damage": False,
    "deformed": False,
    "needs_review": True,
}

V2_SCHEMA_META: list[dict[str, Any]] = [
    {
        "name": "package_type",
        "label": "形状 package_type",
        "type": "select",
        "default": "box",
        "options": [
            {"value": "box", "label": "box 箱体"},
            {"value": "bag", "label": "bag 软包/袋子"},
            {"value": "mail", "label": "mail 信封/文件封"},
            {"value": "cylindrical", "label": "cylindrical 圆柱/可滚"},
            {"value": "irregular", "label": "irregular 异形"},
        ],
    },
    {
        "name": "material_type",
        "label": "材质 material_type",
        "type": "select",
        "default": "cardboard",
        "options": [
            {"value": "paper", "label": "paper 纸封"},
            {"value": "cardboard", "label": "cardboard 纸箱"},
            {"value": "plastic", "label": "plastic 塑料袋"},
            {"value": "bubble", "label": "bubble 气泡袋"},
            {"value": "foam", "label": "foam 泡沫箱"},
            {"value": "vacuum", "label": "vacuum 真空袋"},
            {"value": "other", "label": "other 其他"},
        ],
    },
    {"name": "occluded", "label": "遮挡 occluded", "type": "checkbox", "default": False},
    {"name": "damage", "label": "破损 damage", "type": "checkbox", "default": False},
    {"name": "deformed", "label": "变形 deformed", "type": "checkbox", "default": False},
    {"name": "needs_review", "label": "待复核 needs_review", "type": "checkbox", "default": True},
]

# Keep constants exported for callers
__all__ = [
    "BOOL_ATTRS",
    "MATERIAL_TYPES",
    "PACKAGE_TYPES",
    "SELECT_ATTRS",
    "V2_DEFAULTS",
    "V2_SCHEMA_META",
    "export_dataset_to_cvat_xml",
    "has_v2_attrs",
    "merge_v2_attributes",
    "normalize_v2",
    "v2_attr_path",
    "v2_image_summary",
    "write_v2_attributes",
]


def has_v2_attrs(root: Path) -> bool:
    return (root / "v2_attrs").is_dir()


def v2_attr_path(root: Path, split: str, name: str) -> Path:
    stem = Path(name).stem
    return root / "v2_attrs" / split / f"{stem}.json"


def normalize_v2(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a single instance's V2 attributes dict."""
    src = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {}
    for key, allowed in SELECT_ATTRS.items():
        if key not in src or src[key] is None or str(src[key]).strip() == "":
            out[key] = V2_DEFAULTS[key]
        else:
            val = str(src[key]).strip()
            if val not in allowed:
                raise ValueError(f"invalid v2.{key}={val!r}; allowed={allowed}")
            out[key] = val
    for key in V2_BOOL_ATTRS:
        if key not in src or src[key] is None:
            out[key] = bool(V2_DEFAULTS[key])
        elif isinstance(src[key], bool):
            out[key] = src[key]
        else:
            out[key] = parse_bool(str(src[key]))
    return out


def _read_v2_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def merge_v2_attributes(root: Path, split: str, name: str, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = _read_v2_rows(v2_attr_path(root, split, name))
    merged: list[dict[str, Any]] = []
    for idx, obj in enumerate(objects):
        item = dict(obj)
        raw = rows[idx] if idx < len(rows) else None
        item["v2"] = normalize_v2(raw)
        merged.append(item)
    return merged


def write_v2_attributes(root: Path, split: str, name: str, objects: list[dict[str, Any]]) -> None:
    path = v2_attr_path(root, split, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [normalize_v2(obj.get("v2")) for obj in objects]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def v2_image_summary(root: Path, split: str, name: str) -> dict[str, Any]:
    rows = _read_v2_rows(v2_attr_path(root, split, name))
    review_count = 0
    has_damage = False
    has_deformed = False
    has_rare = False
    for r in rows:
        if not isinstance(r, dict):
            continue
        if bool(r.get("needs_review", False)):
            review_count += 1
        if bool(r.get("damage", False)):
            has_damage = True
        if bool(r.get("deformed", False)):
            has_deformed = True
        if r.get("package_type") in RARE_PACKAGE_TYPES or r.get("material_type") in RARE_MATERIAL_TYPES:
            has_rare = True
    return {
        "review_count": review_count,
        "needs_review": review_count > 0,
        "has_damage": has_damage,
        "has_deformed": has_deformed,
        "has_rare": has_rare,
    }


def export_dataset_to_cvat_xml(root: Path, split: str, out_xml: Path) -> dict[str, Any]:
    """Export dataset split (`images/<split>`, `labels/<split>`, `v2_attrs/<split>`) to CVAT 1.1 XML."""
    from tools.label.instances import parse_label

    folder = image_dir(root, split)
    records: list[dict[str, Any]] = []
    total_insts = 0

    for img_p in sorted(folder.iterdir()):
        if img_p.suffix.lower() not in IMAGE_SUFFIXES or not img_p.is_file():
            continue
        if not is_color_image_name(img_p.name):
            continue
        with Image.open(img_p) as pil:
            w, h = pil.size
        lp = label_path(root, split, img_p.name)
        objects = parse_label(lp.read_text(encoding="utf-8")) if lp.is_file() else []
        rows = _read_v2_rows(v2_attr_path(root, split, img_p.name))

        insts: list[dict[str, Any]] = []
        for idx, obj in enumerate(objects):
            pts = np.asarray(obj["points"], dtype=np.float64)
            pts[:, 0] = (pts[:, 0] * w).clip(0.0, float(w))
            pts[:, 1] = (pts[:, 1] * h).clip(0.0, float(h))
            attrs = normalize_v2(rows[idx] if idx < len(rows) else None)
            insts.append({"poly": pts, "attrs": attrs})
        total_insts += len(insts)
        records.append({
            "src": root.name,
            "file_name": img_p.name,
            "w": w,
            "h": h,
            "insts": insts,
        })

    write_cvat_xml(records, out_xml, task_name=f"package_v2_{root.name}_{split}", prefix_source=False)
    return {
        "path": str(out_xml.resolve()),
        "images": len(records),
        "instances": total_insts,
    }
