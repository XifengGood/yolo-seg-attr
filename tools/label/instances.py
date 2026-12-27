"""带实例号的分割标签。

没有实例号时，每一行多边形仍是一个实例::

    class_index x1 y1 x2 y2 ... xn yn

同一物体的多块轮廓写成同一个 ``id=``::

    class_index id=实例ID x1 y1 x2 y2 ... xn yn

相同 ``class_index`` 和 ``id`` 的轮廓栅格化到同一张掩码上。实例框取这张掩码的外接矩形，
不取单个多边形的框。裁剪和拼接时保留实例号：只要还有一块轮廓留在窗口里，这个实例就还在。
"""

from __future__ import annotations

import math
import re

import cv2
import numpy as np

_ID_TOKEN = re.compile(r"^id=(\d+)$")
_OCC_TOKENS = frozenset({"0", "1", "2", "0.0", "1.0", "2.0", "0.5", "1.5"})
_BOOL_ATTR_TOKENS = frozenset({"0", "1"})


def _looks_like_occ_column(parts: list[str], cursor: int) -> bool:
    """main_detection 分割行：``cls occ x1 y1 ...``，occ 后坐标个数为偶数。"""
    if cursor >= len(parts):
        return False
    if parts[cursor] not in _OCC_TOKENS:
        return False
    tail = parts[cursor + 1 :]
    return len(tail) >= 6 and len(tail) % 2 == 0


def _parse_occ_token(token: str) -> float:
    return float(token)


def _looks_like_attr_pair(parts: list[str], cursor: int) -> bool:
    """``cls broken roll x1 y1 ...``（check_detection）；与 occ 区分：连续两列均为 0/1。"""
    if cursor + 1 >= len(parts):
        return False
    if parts[cursor] not in _BOOL_ATTR_TOKENS or parts[cursor + 1] not in _BOOL_ATTR_TOKENS:
        return False
    tail = parts[cursor + 2 :]
    return len(tail) >= 6 and len(tail) % 2 == 0


def _parse_bool_attr(token: str) -> bool:
    return token == "1"


def _copy_optional_fields(target: dict, source: dict) -> None:
    if source.get("id") is not None:
        target["id"] = int(source["id"])
    if source.get("occ") is not None:
        target["occ"] = float(source["occ"])
    if "broken" in source:
        target["broken"] = bool(source["broken"])
    if "roll" in source:
        target["roll"] = bool(source["roll"])


def _instance_id(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("id")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.isdigit():
        number = int(value)
    else:
        raise ValueError("id")
    if number < 0:
        raise ValueError("id")
    return number


def make_object(
    class_id: int,
    points: list,
    instance_id: object = None,
    *,
    occ: float | None = None,
    broken: bool | None = None,
    roll: bool | None = None,
) -> dict:
    """校验并收成 ``{cls, points, id?}``。坐标限制在 0 到 1。"""
    if isinstance(class_id, bool):
        raise ValueError("cls")
    class_id = int(class_id)
    if class_id < 0:
        raise ValueError("cls")
    cleaned: list[list[float]] = []
    for point in points:
        x_coord = float(point[0])
        y_coord = float(point[1])
        if not math.isfinite(x_coord) or not math.isfinite(y_coord):
            raise ValueError("point")
        cleaned.append([min(1.0, max(0.0, x_coord)), min(1.0, max(0.0, y_coord))])
    if len(cleaned) < 3:
        raise ValueError("polygon")
    item = {"cls": class_id, "points": cleaned}
    parsed = _instance_id(instance_id)
    if parsed is not None:
        item["id"] = parsed
    if occ is not None:
        item["occ"] = float(occ)
    if broken is not None:
        item["broken"] = bool(broken)
    if roll is not None:
        item["roll"] = bool(roll)
    return item


def parse_label(text: str) -> list[dict]:
    """读标签文本。坏行跳过。没有 ``id=`` 的行不带实例号。

    兼容 main_detection：``cls occ x1 y1 ...``（遮挡分档）。

    兼容 check_detection：``cls broken roll x1 y1 ...``（0/1）；与 ``cls 0 0.1 ...``（occ）通过第二列是否为
    单独的 0/1 且第三列仍是 0/1 来区分。
    """
    objects = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            class_id = int(parts[0])
        except ValueError:
            continue
        cursor = 1
        instance_id = None
        matched = _ID_TOKEN.fullmatch(parts[1]) if len(parts) > 1 else None
        if matched:
            instance_id = int(matched.group(1))
            cursor = 2
        broken_value = None
        roll_value = None
        if _looks_like_attr_pair(parts, cursor):
            broken_value = _parse_bool_attr(parts[cursor])
            roll_value = _parse_bool_attr(parts[cursor + 1])
            cursor += 2
        occ_value = None
        if _looks_like_occ_column(parts, cursor):
            occ_value = _parse_occ_token(parts[cursor])
            cursor += 1
        coords = parts[cursor:]
        if len(coords) < 6 or len(coords) % 2 != 0:
            continue
        try:
            points = [[float(coords[index]), float(coords[index + 1])] for index in range(0, len(coords), 2)]
            objects.append(
                make_object(
                    class_id,
                    points,
                    instance_id,
                    occ=occ_value,
                    broken=broken_value,
                    roll=roll_value,
                )
            )
        except ValueError:
            continue
    return objects


def format_label(objects: list[dict]) -> str:
    """写回标签。保留 ``broken roll``、``occ``、``id=`` 列（若存在）。"""
    lines = []
    for item in objects:
        numbers = [str(int(item["cls"]))]
        if item.get("id") is not None:
            numbers.append(f"id={int(item['id'])}")
        if "broken" in item or "roll" in item:
            numbers.append("1" if item.get("broken") else "0")
            numbers.append("1" if item.get("roll") else "0")
        if item.get("occ") is not None:
            occ = float(item["occ"])
            numbers.append(str(int(occ)) if occ == int(occ) else f"{occ:g}")
        for x_coord, y_coord in item["points"]:
            numbers.append(f"{float(x_coord):.6f}")
            numbers.append(f"{float(y_coord):.6f}")
        lines.append(" ".join(numbers))
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def group_objects(objects: list[dict]) -> list[dict]:
    """按实例号分组。无 ``id`` 的轮廓各自一组。"""
    order: list[tuple] = []
    groups: dict[tuple, dict] = {}
    for index, item in enumerate(objects):
        instance_id = item.get("id")
        if instance_id is None:
            key = ("solo", index)
        else:
            key = ("shared", int(item["cls"]), int(instance_id))
        if key not in groups:
            groups[key] = {
                "cls": int(item["cls"]),
                "id": None if instance_id is None else int(instance_id),
                "parts": [],
            }
            order.append(key)
        groups[key]["parts"].append(item["points"])
    return [groups[key] for key in order]


def instance_id_token(token: str) -> int | None:
    """解析 ``id=N`` 标记；普通坐标返回 None。格式不对时抛错。"""
    if not token.startswith("id="):
        return None
    matched = _ID_TOKEN.fullmatch(token)
    if not matched:
        raise ValueError(f"invalid instance id {token!r}: expected 'id=<int>'")
    return int(matched.group(1))


def _pixels(points: list, width: int, height: int) -> np.ndarray:
    return np.array(
        [
            [
                int(round(min(1.0, max(0.0, float(x_coord))) * (width - 1))),
                int(round(min(1.0, max(0.0, float(y_coord))) * (height - 1))),
            ]
            for x_coord, y_coord in points
        ],
        dtype=np.int32,
    )


def _bridge_mask(mask: np.ndarray) -> np.ndarray:
    """拉近多块掩码之间的空隙，仍不连通时用凸包，便于收成单轮廓训练用。"""
    binary = (mask > 0).astype(np.uint8) * 255
    count, _ = cv2.connectedComponents(binary, connectivity=8)
    if count - 1 <= 1:
        return binary
    limit = max(binary.shape) // 2
    radius = 1
    closed = binary
    while radius <= limit:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        count, _ = cv2.connectedComponents(closed, connectivity=8)
        if count - 1 <= 1:
            break
        radius *= 2
    if count - 1 > 1:
        points = cv2.findNonZero(binary)
        if points is None:
            return closed
        hull = cv2.convexHull(points)
        filled = np.zeros_like(binary)
        cv2.fillConvexPoly(filled, hull.reshape(-1, 2), 255)
        return filled
    return closed


def _mask_to_polygon(mask: np.ndarray, width: int, height: int) -> list[list[float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    return [
        [
            min(1.0, max(0.0, float(x_coord) / width)),
            min(1.0, max(0.0, float(y_coord) / height)),
        ]
        for x_coord, y_coord in contour.reshape(-1, 2)
    ]


def instance_segment_polygons(
    objects: list[dict],
    width: int,
    height: int,
    *,
    bridge: bool = False,
) -> list[tuple[int, np.ndarray]]:
    """按 ``id=`` 分组合成训练/推理用轮廓：磁盘标签可保留多行，加载时每个逻辑实例一条 (N,2) 多边形。"""
    width = int(width)
    height = int(height)
    if width < 2 or height < 2:
        raise ValueError("size")
    segments: list[tuple[int, np.ndarray]] = []
    for group in group_objects(objects):
        parts = group["parts"]
        if len(parts) == 1 and len(parts[0]) >= 3:
            segments.append((int(group["cls"]), np.asarray(parts[0], dtype=np.float32)))
            continue
        mask = np.zeros((height, width), np.uint8)
        for part in parts:
            if len(part) < 3:
                continue
            cv2.fillPoly(mask, [_pixels(part, width, height)], 1)
        if not mask.any():
            continue
        raster = mask * 255
        if bridge:
            raster = _bridge_mask(raster)
        polygon = _mask_to_polygon(raster, width, height)
        if len(polygon) < 3:
            continue
        segments.append((int(group["cls"]), np.asarray(polygon, dtype=np.float32)))
    return segments


def build_instances(objects: list[dict], width: int, height: int) -> list[dict]:
    """把轮廓收成实例。

    没有实例号的轮廓各自成实例。相同类别和实例号的轮廓画进同一张掩码。
    返回的 ``bbox`` 是掩码里有像素的外接矩形，归一化到图像宽高，右下角不含在像素外。
    """
    width = int(width)
    height = int(height)
    if width < 2 or height < 2 or width > 20000 or height > 20000:
        raise ValueError("size")
    instances = []
    for group in group_objects(objects):
        mask = np.zeros((height, width), np.uint8)
        for part in group["parts"]:
            if len(part) < 3:
                continue
            cv2.fillPoly(mask, [_pixels(part, width, height)], 1)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        bbox = (
            float(xs.min()) / width,
            float(ys.min()) / height,
            min(1.0, float(xs.max() + 1) / width),
            min(1.0, float(ys.max() + 1) / height),
        )
        instances.append(
            {
                "cls": group["cls"],
                "id": group["id"],
                "parts": len(group["parts"]),
                "bbox": bbox,
                "mask": mask,
            }
        )
    return instances


def _dedupe(points: list[tuple[float, float]], tol: float = 1e-6) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for point in points:
        if cleaned and abs(cleaned[-1][0] - point[0]) <= tol and abs(cleaned[-1][1] - point[1]) <= tol:
            continue
        cleaned.append(point)
    if len(cleaned) > 1 and abs(cleaned[0][0] - cleaned[-1][0]) <= tol and abs(cleaned[0][1] - cleaned[-1][1]) <= tol:
        cleaned.pop()
    return cleaned


def _clip_rect(points: list, x1: float, y1: float, x2: float, y2: float) -> list[tuple[float, float]]:
    """用矩形裁多边形。边上的点保留。"""

    def clip_edge(poly: list[tuple[float, float]], inside, intersect) -> list[tuple[float, float]]:
        if not poly:
            return []
        output: list[tuple[float, float]] = []
        previous = poly[-1]
        previous_inside = inside(previous)
        for current in poly:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(intersect(previous, current))
                output.append(current)
            elif previous_inside:
                output.append(intersect(previous, current))
            previous = current
            previous_inside = current_inside
        return output

    def cross_x(edge: float, start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        delta = end[0] - start[0]
        ratio = 0.0 if delta == 0 else (edge - start[0]) / delta
        return (edge, start[1] + (end[1] - start[1]) * ratio)

    def cross_y(edge: float, start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        delta = end[1] - start[1]
        ratio = 0.0 if delta == 0 else (edge - start[1]) / delta
        return (start[0] + (end[0] - start[0]) * ratio, edge)

    polygon = [(float(point[0]), float(point[1])) for point in points]
    polygon = clip_edge(polygon, lambda point: point[0] >= x1, lambda start, end: cross_x(x1, start, end))
    polygon = clip_edge(polygon, lambda point: point[0] <= x2, lambda start, end: cross_x(x2, start, end))
    polygon = clip_edge(polygon, lambda point: point[1] >= y1, lambda start, end: cross_y(y1, start, end))
    polygon = clip_edge(polygon, lambda point: point[1] <= y2, lambda start, end: cross_y(y2, start, end))
    return polygon


def _copy_kept(item: dict, points: list[list[float]]) -> dict:
    copied: dict = {"cls": int(item["cls"]), "points": points}
    _copy_optional_fields(copied, item)
    return copied


def clip_polygons(objects: list[dict], window: tuple[float, float, float, float]) -> list[dict]:
    """把轮廓裁进窗口，再按窗口重新归一化。

    窗口是原图上的 ``x1 y1 x2 y2``。某一块被裁没时丢掉这一块，同一实例号的其他块留下。
    调用方再用 :func:`build_instances` 按剩下的轮廓重算框。
    """
    x1, y1, x2, y2 = (float(value) for value in window)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or not (x2 > x1 and y2 > y1):
        raise ValueError("window")
    span_x = x2 - x1
    span_y = y2 - y1
    kept = []
    for item in objects:
        clipped = _dedupe(_clip_rect(item["points"], x1, y1, x2, y2))
        if len(clipped) < 3:
            continue
        points = [
            [
                min(1.0, max(0.0, (point[0] - x1) / span_x)),
                min(1.0, max(0.0, (point[1] - y1) / span_y)),
            ]
            for point in clipped
        ]
        if len(_dedupe([(point[0], point[1]) for point in points])) < 3:
            continue
        kept.append(_copy_kept(item, points))
    return kept


def _shift_id(item: dict, offset: int) -> dict:
    copied: dict = {
        "cls": int(item["cls"]),
        "points": [[float(point[0]), float(point[1])] for point in item["points"]],
    }
    _copy_optional_fields(copied, item)
    if item.get("id") is not None:
        copied["id"] = int(item["id"]) + offset
    return copied


def _next_offset(objects: list[dict], offset: int) -> int:
    ids = [int(item["id"]) for item in objects if item.get("id") is not None]
    if not ids:
        return offset
    return offset + max(ids) + 1


def place_polygons(
    objects: list[dict],
    box: tuple[float, float, float, float],
    id_offset: int = 0,
) -> list[dict]:
    """把归一化轮廓放进目标图的一个矩形，并给已有实例号加上偏移。

    没有实例号的轮廓仍然没有实例号，不会和别的轮廓合成一个实例。
    """
    x1, y1, x2, y2 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or not (x2 > x1 and y2 > y1):
        raise ValueError("box")
    if id_offset < 0:
        raise ValueError("id")
    span_x = x2 - x1
    span_y = y2 - y1
    placed = []
    for item in objects:
        shifted = _shift_id(item, id_offset)
        shifted["points"] = [
            [
                min(1.0, max(0.0, x1 + float(point[0]) * span_x)),
                min(1.0, max(0.0, y1 + float(point[1]) * span_y)),
            ]
            for point in item["points"]
        ]
        placed.append(shifted)
    return placed


def stack_labels(groups: list[list[dict]]) -> list[dict]:
    """MixUp 这类同坐标系叠加：轮廓坐标不动，实例号错开，避免两张图的同一个号被合成一个实例。"""
    placed = []
    offset = 0
    for objects in groups:
        placed.extend(_shift_id(item, offset) for item in objects)
        offset = _next_offset(objects, offset)
    return placed


def mosaic_labels(tiles: list[tuple[list[dict], tuple[float, float, float, float]]]) -> list[dict]:
    """Mosaic：每张图放进目标矩形，实例号按图错开。"""
    placed = []
    offset = 0
    for objects, box in tiles:
        placed.extend(place_polygons(objects, box, offset))
        offset = _next_offset(objects, offset)
    return placed
