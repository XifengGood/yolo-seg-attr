"""Bidirectional CVAT 1.1 XML export/import tool for `package` + 5-attribute (+ needs_review) schema.

Subcommands:
  export: Convert existing COCO datasets into rule-prefilled CVAT 1.1 XMLs (per-source + merged).
  import: Parse & validate reviewed CVAT 1.1 XML(s) into canonical JSON + Stage-2 JSONL + report.

Examples:
  .\\.env\\python.exe tools\\cvat_io.py export
  .\\.env\\python.exe tools\\cvat_io.py import --xml data\\cvat_prefill\\all_prefill.xml --out-dir data\\v2_attrs
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Canonical Schema (single source of truth; mirrors docs/cvat_labels.json)
# ---------------------------------------------------------------------------
LABEL_NAME = "package"
LABEL_COLOR = "#00c853"
LABEL_TYPE = "polygon"

PACKAGE_TYPES = ("box", "bag", "mail", "cylindrical", "irregular")
MATERIAL_TYPES = ("paper", "cardboard", "plastic", "bubble", "foam", "vacuum", "other")
SELECT_ATTRS: dict[str, tuple[str, ...]] = {
    "package_type": PACKAGE_TYPES,
    "material_type": MATERIAL_TYPES,
}
BOOL_ATTRS: tuple[str, ...] = ("damage", "deformed", "needs_review")
CANONICAL_BOOL_ATTRS: tuple[str, ...] = ("occluded", "damage", "deformed", "needs_review")
ALL_ATTRS: tuple[str, ...] = tuple(SELECT_ATTRS.keys()) + CANONICAL_BOOL_ATTRS

LABEL_SCHEMA: list[dict[str, Any]] = [
    {
        "name": LABEL_NAME,
        "color": LABEL_COLOR,
        "type": LABEL_TYPE,
        "attributes": [
            {
                "name": "package_type",
                "mutable": False,
                "input_type": "select",
                "default_value": "box",
                "values": list(PACKAGE_TYPES),
            },
            {
                "name": "material_type",
                "mutable": False,
                "input_type": "select",
                "default_value": "cardboard",
                "values": list(MATERIAL_TYPES),
            },
            {
                "name": "damage",
                "mutable": False,
                "input_type": "checkbox",
                "default_value": "false",
                "values": ["false"],
            },
            {
                "name": "deformed",
                "mutable": False,
                "input_type": "checkbox",
                "default_value": "false",
                "values": ["false"],
            },
            {
                "name": "needs_review",
                "mutable": False,
                "input_type": "checkbox",
                "default_value": "false",
                "values": ["false"],
            },
        ],
    }
]

SOURCES: dict[str, str] = {
    "aq": "raw/2d-安庆-402张",
    "cx": "raw/2d新规则-长兴-785张",
    "d3": "raw/3d转2d-545",
    "nc": "raw/nc-91张",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def poly_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def parse_bool(val: str) -> bool:
    v = str(val).strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean attribute value: {val!r}")


def format_bool(val: bool) -> str:
    return "true" if val else "false"


def prefill_attributes(
    orig_cat: str,
    orig_attrs: dict[str, Any] | None,
    src: str,
    is_vacuum: bool,
) -> dict[str, Any]:
    """Rule-based prefill from legacy category/attributes into canonical V2 schema."""
    attrs = orig_attrs or {}
    if orig_cat == "box":
        package_type, material_type, needs_review = "box", "cardboard", False
    elif orig_cat == "bubble_box":
        package_type, material_type, needs_review = "box", "foam", False
    elif orig_cat == "box_in_bag":
        package_type, material_type, needs_review = "box", "plastic", True
    elif orig_cat == "mail":
        package_type, material_type, needs_review = "mail", "paper", True
    elif orig_cat == "bag":
        package_type = "bag"
        material_type = "vacuum" if is_vacuum else "plastic"
        needs_review = True
    elif orig_cat == "bubble_bag":
        package_type = "bag"
        material_type = "vacuum" if is_vacuum else "bubble"
        needs_review = True
    else:
        raise ValueError(f"Unsupported legacy category for prefill: {orig_cat!r}")

    if bool(attrs.get("roll", False)):
        package_type = "cylindrical"
        needs_review = True

    occluded = bool(attrs.get("occluded", False))
    if src in ("d3", "ext"):
        needs_review = True

    if bool(attrs.get("broken", False)):
        damage = True
        deformed = False
        needs_review = True
    else:
        damage = False
        deformed = False

    return {
        "package_type": package_type,
        "material_type": material_type,
        "occluded": occluded,
        "damage": damage,
        "deformed": deformed,
        "needs_review": needs_review,
    }


def load_vacuum_keys(vac_path: Path) -> set[str]:
    if not vac_path.exists():
        return set()
    data = json.loads(vac_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return set(data)
    return set(data.get("vacuum_keys", []))


def load_coco_source(src: str, src_dir: Path, vacuum_keys: set[str], warnings: list[str]) -> list[dict[str, Any]]:
    jsons = list(src_dir.rglob("annotations/*.json"))
    if len(jsons) != 1:
        raise RuntimeError(f"[{src}] expected 1 annotation json under {src_dir}, got {jsons}")
    jf = jsons[0]
    img_dir = jf.parent.parent / "images" / "Train"
    d = json.loads(jf.read_text(encoding="utf-8"))
    cat_name = {c["id"]: c["name"] for c in d["categories"]}
    supported = {"bag", "box", "mail", "bubble_bag", "box_in_bag", "bubble_box"}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    records: list[dict[str, Any]] = []
    for im in d["images"]:
        path = img_dir / im["file_name"]
        if not path.exists():
            warnings.append(f"[{src}] missing image file: {path}")
            continue
        with Image.open(path) as pil:
            w, h = pil.size
        if (w, h) != (int(im["width"]), int(im["height"])):
            warnings.append(
                f"[{src}] size mismatch {im['file_name']}: json {im['width']}x{im['height']} vs file {w}x{h}"
            )

        insts: list[dict[str, Any]] = []
        for a in anns_by_img.get(im["id"], []):
            cname = cat_name.get(a["category_id"])
            if cname not in supported:
                warnings.append(f"[{src}] {im['file_name']}: dropped unused category '{cname}'")
                continue
            polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
            if not polys:
                warnings.append(f"[{src}] {im['file_name']}: ann {a['id']} has no valid polygon, dropped")
                continue
            if len(polys) > 1:
                warnings.append(f"[{src}] {im['file_name']}: ann {a['id']} has {len(polys)} polygons, kept largest")
            poly = max(polys, key=poly_area)
            poly[:, 0] = poly[:, 0].clip(0, w)
            poly[:, 1] = poly[:, 1].clip(0, h)
            if poly_area(poly) < 16.0:
                warnings.append(f"[{src}] {im['file_name']}: ann {a['id']} degenerate after clipping, dropped")
                continue

            key = f"{src}|{im['file_name']}|{a['id']}"
            is_vac = cname in ("bag", "bubble_bag") and (key in vacuum_keys)
            v2_attrs = prefill_attributes(cname, a.get("attributes"), src, is_vac)
            insts.append({
                "poly": poly,
                "attrs": v2_attrs,
                "orig_cat": cname,
                "orig_ann_id": int(a["id"]),
            })

        records.append({
            "src": src,
            "file_name": im["file_name"],
            "w": w,
            "h": h,
            "insts": insts,
        })
    return records


def load_ext_source(ext_dir: Path, n_mail: int, n_bbox: int) -> list[dict[str, Any]]:
    """Optional stratified sampling from 3D_train_mail_bubble_box (same logic as prepare_data.py)."""
    supported = {"bag", "box", "mail", "bubble_bag", "box_in_bag", "bubble_box"}
    sub_dirs = sorted({p.parent.parent for p in ext_dir.rglob("annotations/*_selected.json")})
    pool_by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sub in sub_dirs:
        sub_tag = sub.name[:12].replace("-", "").replace("_", "")
        img_lookup = {p.name: p for p in (sub / "images").rglob("*.jpg")}
        seen_files: set[str] = set()
        for jf in sorted((sub / "annotations").glob("*_selected.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            cat_name = {c["id"]: c["name"] for c in d["categories"]}
            anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for a in d["annotations"]:
                anns_by_img[a["image_id"]].append(a)
            for im in d["images"]:
                sanitized = im["file_name"].replace(":", "-")
                if sanitized in seen_files or sanitized not in img_lookup:
                    continue
                seen_files.add(sanitized)
                w, h = int(im["width"]), int(im["height"])
                insts = []
                for a in anns_by_img.get(im["id"], []):
                    cname = cat_name.get(a["category_id"])
                    if cname not in supported:
                        continue
                    polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
                    if not polys:
                        continue
                    poly = max(polys, key=poly_area)
                    poly[:, 0] = poly[:, 0].clip(0, w)
                    poly[:, 1] = poly[:, 1].clip(0, h)
                    if poly_area(poly) < 16.0:
                        continue
                    v2_attrs = prefill_attributes(cname, a.get("attributes"), "ext", False)
                    insts.append({
                        "poly": poly,
                        "attrs": v2_attrs,
                        "orig_cat": cname,
                        "orig_ann_id": int(a["id"]),
                    })
                if not insts:
                    continue
                pool_by_sub[sub.name].append({
                    "src": "ext",
                    "file_name": f"{sub_tag}_{sanitized}",
                    "w": w,
                    "h": h,
                    "insts": insts,
                    "has_mail": any(x["orig_cat"] == "mail" for x in insts),
                    "has_bbox": any(x["orig_cat"] == "bubble_box" for x in insts),
                })

    def stratified_pick(flag_key: str, target_n: int, already: set[str]) -> list[dict[str, Any]]:
        buckets = {
            s: sorted([r for r in recs if r[flag_key] and r["file_name"] not in already], key=lambda r: r["file_name"])
            for s, recs in pool_by_sub.items()
        }
        buckets = {s: v for s, v in buckets.items() if v}
        if not buckets or target_n <= 0:
            return []
        rem_quota = target_n
        alloc = {s: 0 for s in buckets}
        rem_subs = list(buckets.keys())
        while rem_quota > 0 and rem_subs:
            share = max(1, rem_quota // len(rem_subs))
            next_subs = []
            for s in rem_subs:
                avail = len(buckets[s]) - alloc[s]
                take = min(avail, share, rem_quota)
                alloc[s] += take
                rem_quota -= take
                if alloc[s] < len(buckets[s]):
                    next_subs.append(s)
            rem_subs = next_subs
        picked = []
        for s, k in alloc.items():
            if k <= 0:
                continue
            arr = buckets[s]
            for i in np.linspace(0, len(arr) - 1, k, dtype=int):
                picked.append(arr[int(i)])
        return picked

    chosen: list[dict[str, Any]] = []
    chosen_names: set[str] = set()
    for r in stratified_pick("has_mail", n_mail, chosen_names):
        chosen.append(r)
        chosen_names.add(r["file_name"])
    for r in stratified_pick("has_bbox", n_bbox, chosen_names):
        chosen.append(r)
        chosen_names.add(r["file_name"])
    return chosen


def write_cvat_xml(
    records: list[dict[str, Any]],
    out_path: Path,
    task_name: str,
    prefix_source: bool = False,
) -> None:
    """Write a CVAT for images 1.1 XML file."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(records))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "flipped").text = "False"

    labels_el = ET.SubElement(task, "labels")
    for lbl in LABEL_SCHEMA:
        lbl_el = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl_el, "name").text = lbl["name"]
        ET.SubElement(lbl_el, "color").text = lbl["color"]
        ET.SubElement(lbl_el, "type").text = lbl["type"]
        attrs_el = ET.SubElement(lbl_el, "attributes")
        for attr in lbl["attributes"]:
            a_el = ET.SubElement(attrs_el, "attribute")
            ET.SubElement(a_el, "name").text = attr["name"]
            ET.SubElement(a_el, "mutable").text = str(attr["mutable"])
            ET.SubElement(a_el, "input_type").text = attr["input_type"]
            ET.SubElement(a_el, "default_value").text = attr["default_value"]
            ET.SubElement(a_el, "values").text = "\n".join(attr["values"])

    for idx, rec in enumerate(records):
        img_name = f"{rec['src']}_{rec['file_name']}" if prefix_source else rec["file_name"]
        img_el = ET.SubElement(
            root,
            "image",
            id=str(idx),
            name=img_name,
            width=str(rec["w"]),
            height=str(rec["h"]),
        )
        for ins in rec["insts"]:
            attrs = ins["attrs"]
            pts_str = ";".join(f"{x:.2f},{y:.2f}" for x, y in ins["poly"])
            poly_el = ET.SubElement(
                img_el,
                "polygon",
                label=LABEL_NAME,
                source="auto",
                occluded="1" if attrs["occluded"] else "0",
                points=pts_str,
                z_order="0",
            )
            for aname in SELECT_ATTRS:
                ET.SubElement(poly_el, "attribute", name=aname).text = str(attrs[aname])
            for aname in BOOL_ATTRS:
                ET.SubElement(poly_el, "attribute", name=aname).text = format_bool(bool(attrs[aname]))

    ET.indent(root, space="  ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)


def format_attr_summary(records_or_anns: list[dict[str, Any]], is_flat: bool = False) -> list[str]:
    counts: dict[str, Counter[str]] = {k: Counter() for k in ALL_ATTRS}
    total = 0
    if is_flat:
        for ann in records_or_anns:
            total += 1
            for k in ALL_ATTRS:
                v = ann["attributes"][k]
                counts[k][format_bool(v) if isinstance(v, bool) else str(v)] += 1
    else:
        for rec in records_or_anns:
            for ins in rec["insts"]:
                total += 1
                for k in ALL_ATTRS:
                    v = ins["attrs"][k]
                    counts[k][format_bool(v) if isinstance(v, bool) else str(v)] += 1

    lines = [f"Total instances: **{total}**", ""]
    for k in ALL_ATTRS:
        lines.append(f"### `{k}`")
        lines.append("| value | count | pct |")
        lines.append("|---|---:|---:|")
        if k in SELECT_ATTRS:
            keys = list(SELECT_ATTRS[k])
        else:
            keys = ["true", "false"]
        for val in keys:
            c = counts[k][val]
            pct = (100.0 * c / total) if total else 0.0
            lines.append(f"| `{val}` | {c} | {pct:.1f}% |")
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Subcommand: export
# ---------------------------------------------------------------------------
def cmd_export(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vac_keys = load_vacuum_keys(Path(args.vacuum_json))
    print(f"loaded {len(vac_keys)} vacuum_bag overrides from {args.vacuum_json}")

    warnings: list[str] = []
    all_records: list[dict[str, Any]] = []
    src_stats: list[tuple[str, int, int, Path]] = []

    for src in args.sources:
        if src not in SOURCES:
            raise ValueError(f"Unknown source '{src}'. Valid: {list(SOURCES.keys())}")
        recs = load_coco_source(src, ROOT / SOURCES[src], vac_keys, warnings)
        out_xml = out_dir / src / "annotations.xml"
        write_cvat_xml(recs, out_xml, task_name=f"package_v2_{src}", prefix_source=False)
        n_inst = sum(len(r["insts"]) for r in recs)
        src_stats.append((src, len(recs), n_inst, out_xml))
        all_records.extend(recs)
        print(f"exported {src:<4}: {len(recs):4d} images, {n_inst:5d} instances -> {out_xml}")

    if args.include_ext:
        ext_recs = load_ext_source(Path(args.ext_dir), args.ext_mail, args.ext_bbox)
        out_xml = out_dir / "ext" / "annotations.xml"
        write_cvat_xml(ext_recs, out_xml, task_name="package_v2_ext", prefix_source=False)
        n_inst = sum(len(r["insts"]) for r in ext_recs)
        src_stats.append(("ext", len(ext_recs), n_inst, out_xml))
        all_records.extend(ext_recs)
        print(f"exported {'ext':<4}: {len(ext_recs):4d} images, {n_inst:5d} instances -> {out_xml}")

    merged_xml = out_dir / "all_prefill.xml"
    write_cvat_xml(all_records, merged_xml, task_name="package_v2_all", prefix_source=True)
    total_imgs = len(all_records)
    total_insts = sum(len(r["insts"]) for r in all_records)
    print(f"exported all : {total_imgs:4d} images, {total_insts:5d} instances -> {merged_xml}")

    # Write summary report
    lines = [
        "# CVAT 1.1 Prefill Export Summary",
        "",
        "## Per-source files",
        "| source | images | instances | xml |",
        "|---|---:|---:|---|",
    ]
    for src, ni, nins, xp in src_stats:
        lines.append(f"| `{src}` | {ni} | {nins} | `{xp.as_posix()}` |")
    lines.append(f"| **all (merged)** | **{total_imgs}** | **{total_insts}** | `{merged_xml.as_posix()}` |")
    lines.append("")
    lines.append("## Prefilled attribute distributions")
    lines.append("")
    lines.extend(format_attr_summary(all_records, is_flat=False))
    lines.append(f"## Warnings ({len(warnings)})")
    if warnings:
        lines.extend(f"- {w}" for w in warnings[:200])
    else:
        lines.append("- None")
    summary_path = out_dir / "prefill_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary written -> {summary_path}")


# ---------------------------------------------------------------------------
# Subcommand: import
# ---------------------------------------------------------------------------
def resolve_xml_inputs(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat, recursive=True))
        if matched:
            paths.extend(Path(m) for m in matched)
        else:
            p = Path(pat)
            if p.exists():
                paths.append(p)
            else:
                raise FileNotFoundError(f"XML file not found: {pat}")
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def infer_source(file_name: str, xml_path: Path, multi_xml: bool) -> str:
    stem_prefix = file_name.split("_", 1)[0]
    if stem_prefix in (*SOURCES.keys(), "ext"):
        return stem_prefix
    parent_name = xml_path.parent.name
    if parent_name in (*SOURCES.keys(), "ext"):
        return parent_name
    return parent_name if multi_xml else "cvat"


def cmd_import(args: argparse.Namespace) -> None:
    xml_paths = resolve_xml_inputs(args.xml)
    multi_xml = len(xml_paths) > 1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images_out: list[dict[str, Any]] = []
    anns_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []

    seen_img_keys: set[tuple[str, str]] = set()
    next_img_id = 1
    next_ann_id = 1

    for xp in xml_paths:
        tree = ET.parse(str(xp))
        root = tree.getroot()
        ver = (root.findtext("version") or "").strip()
        if ver and ver != "1.1":
            warnings.append(f"[{xp.name}] unexpected CVAT XML version '{ver}' (expected '1.1')")

        for img_el in root.findall("image"):
            file_name = img_el.attrib["name"]
            w = int(img_el.attrib["width"])
            h = int(img_el.attrib["height"])
            src = infer_source(file_name, xp, multi_xml)

            img_key = (src, file_name)
            if img_key in seen_img_keys:
                msg = f"[{xp.name}] duplicate image entry ({src}, {file_name})"
                if args.strict:
                    errors.append(msg)
                    continue
                warnings.append(msg + ", skipped")
                continue
            seen_img_keys.add(img_key)

            img_id = next_img_id
            next_img_id += 1
            images_out.append({
                "id": img_id,
                "file_name": file_name,
                "width": w,
                "height": h,
                "source": src,
                "xml": xp.as_posix(),
            })

            for poly_el in img_el.findall("polygon"):
                lbl = poly_el.attrib.get("label", "")
                if lbl != LABEL_NAME:
                    msg = f"[{xp.name}] {file_name}: invalid label {lbl!r} (expected {LABEL_NAME!r})"
                    if args.strict:
                        errors.append(msg)
                    else:
                        warnings.append(msg + ", skipped")
                    continue

                pts_raw = poly_el.attrib.get("points", "").strip()
                try:
                    pairs = [p.split(",") for p in pts_raw.split(";") if p.strip()]
                    pts = np.array([[float(x), float(y)] for x, y in pairs], dtype=np.float64)
                    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                        raise ValueError("polygon must have >= 3 valid (x,y) points")
                except Exception as exc:
                    msg = f"[{xp.name}] {file_name}: invalid polygon points ({exc})"
                    if args.strict:
                        errors.append(msg)
                    else:
                        warnings.append(msg + ", skipped")
                    continue

                # Parse and validate attributes
                raw_attrs: dict[str, str] = {}
                for a_el in poly_el.findall("attribute"):
                    raw_attrs[a_el.attrib["name"]] = (a_el.text or "").strip()

                parsed_attrs: dict[str, Any] = {}
                attr_ok = True
                for aname, allowed in SELECT_ATTRS.items():
                    if aname not in raw_attrs:
                        msg = f"[{xp.name}] {file_name}: missing select attribute '{aname}'"
                        (errors if args.strict else warnings).append(msg)
                        attr_ok = False
                        continue
                    val = raw_attrs[aname]
                    if val not in allowed:
                        msg = f"[{xp.name}] {file_name}: invalid {aname}={val!r} (allowed: {allowed})"
                        (errors if args.strict else warnings).append(msg)
                        attr_ok = False
                        continue
                    parsed_attrs[aname] = val

                for aname in BOOL_ATTRS:
                    if aname not in raw_attrs:
                        if aname == "needs_review":
                            parsed_attrs[aname] = False
                            warnings.append(f"[{xp.name}] {file_name}: missing '{aname}', defaulted to false")
                            continue
                        msg = f"[{xp.name}] {file_name}: missing checkbox attribute '{aname}'"
                        (errors if args.strict else warnings).append(msg)
                        attr_ok = False
                        continue
                    try:
                        parsed_attrs[aname] = parse_bool(raw_attrs[aname])
                    except ValueError as exc:
                        msg = f"[{xp.name}] {file_name}: {aname} -> {exc}"
                        (errors if args.strict else warnings).append(msg)
                        attr_ok = False

                if not attr_ok:
                    continue

                # Native CVAT polygon occluded attribute (shortcut Q); fallback to legacy <attribute name="occluded">
                xml_occ_str = poly_el.attrib.get("occluded")
                if xml_occ_str is not None:
                    parsed_attrs["occluded"] = xml_occ_str.strip() in ("1", "true", "True")
                elif "occluded" in raw_attrs:
                    parsed_attrs["occluded"] = parse_bool(raw_attrs["occluded"])
                    warnings.append(f"[{xp.name}] {file_name}: missing polygon occluded attr, used legacy <attribute name='occluded'>")
                else:
                    parsed_attrs["occluded"] = False
                    warnings.append(f"[{xp.name}] {file_name}: missing occluded property, defaulted to false")

                x0, y0 = pts.min(axis=0)
                x1, y1 = pts.max(axis=0)
                bbox = [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)]
                area = round(poly_area(pts), 2)
                poly_flat = pts.round(2).tolist()

                ann_id = next_ann_id
                next_ann_id += 1
                anns_out.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "file_name": file_name,
                    "source": src,
                    "width": w,
                    "height": h,
                    "label": LABEL_NAME,
                    "polygon": poly_flat,
                    "bbox": bbox,
                    "area": area,
                    "attributes": parsed_attrs,
                })

    if errors:
        print(f"VALIDATION FAILED with {len(errors)} error(s):", file=sys.stderr)
        for e in errors[:50]:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    dataset = {
        "schema": {
            "label": LABEL_NAME,
            "package_type": list(PACKAGE_TYPES),
            "material_type": list(MATERIAL_TYPES),
            "bool_attributes": list(CANONICAL_BOOL_ATTRS),
        },
        "images": images_out,
        "annotations": anns_out,
    }
    dataset_path = out_dir / "dataset.json"
    dataset_path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")

    jsonl_path = out_dir / "stage2_instances.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for ann in anns_out:
            fout.write(json.dumps(ann, ensure_ascii=False) + "\n")

    # Report
    src_img_cnt = Counter(im["source"] for im in images_out)
    src_ann_cnt = Counter(a["source"] for a in anns_out)
    lines = [
        "# CVAT 1.1 Import Report",
        "",
        f"Imported from {len(xml_paths)} XML file(s): " + ", ".join(f"`{p.as_posix()}`" for p in xml_paths),
        "",
        "## Counts by source",
        "| source | images | instances |",
        "|---|---:|---:|",
    ]
    for s in sorted(set(src_img_cnt) | set(src_ann_cnt)):
        lines.append(f"| `{s}` | {src_img_cnt[s]} | {src_ann_cnt[s]} |")
    lines.append(f"| **total** | **{len(images_out)}** | **{len(anns_out)}** |")
    lines.append("")
    lines.append("## Attribute distributions")
    lines.append("")
    lines.extend(format_attr_summary(anns_out, is_flat=True))
    lines.append(f"## Validation warnings ({len(warnings)})")
    if warnings:
        lines.extend(f"- {w}" for w in warnings[:200])
    else:
        lines.append("- None")

    report_path = out_dir / "import_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"imported {len(images_out)} images, {len(anns_out)} instances, {len(warnings)} warning(s)")
    print(f"  dataset.json           -> {dataset_path}")
    print(f"  stage2_instances.jsonl -> {jsonl_path}")
    print(f"  import_report.md       -> {report_path}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CVAT 1.1 XML export/import for package + 5-attribute schema")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export existing COCO datasets to rule-prefilled CVAT 1.1 XML")
    p_exp.add_argument("--out-dir", default=str(ROOT / "data" / "cvat_prefill"))
    p_exp.add_argument("--vacuum-json", default=str(ROOT / "data" / "vacuum_ids.json"))
    p_exp.add_argument("--sources", nargs="+", default=list(SOURCES.keys()))
    p_exp.add_argument("--include-ext", action="store_true", help="Also export sampled ext images")
    p_exp.add_argument("--ext-dir", default=str(ROOT / "raw" / "3D_train_mail_bubble_box"))
    p_exp.add_argument("--ext-mail", type=int, default=400)
    p_exp.add_argument("--ext-bbox", type=int, default=400)
    p_exp.set_defaults(func=cmd_export)

    p_imp = sub.add_parser("import", help="Import & validate CVAT 1.1 XML(s) into canonical JSON + JSONL")
    p_imp.add_argument("--xml", nargs="+", required=True, help="One or more CVAT 1.1 XML paths or globs")
    p_imp.add_argument("--out-dir", default=str(ROOT / "data" / "v2_attrs"))
    p_imp.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True,
                       help="Fail on any unknown label or invalid attribute value (default: True)")
    p_imp.set_defaults(func=cmd_import)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
