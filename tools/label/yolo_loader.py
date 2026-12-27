"""YOLO 分割标签加载：支持可选 ``class id=N x y ...``（与 Ultralytics PR #27231 行为对齐）。

在尚未合并该 PR 的 Ultralytics 版本上，可先调用 :func:`apply_ultralytics_patch`，再 ``YOLO(...).train()``。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:
    from tools.label.instances import build_instances, instance_id_token, instance_segment_polygons, parse_label
except ImportError:
    from instances import build_instances, instance_id_token, instance_segment_polygons, parse_label

# 训练前由 train_seg 设置：同 id 多块轮廓在加载时是否做形态学合并再收成单多边形
BRIDGE_INSTANCES = False


def configure_training_loader(*, bridge_instances: bool = False) -> None:
    global BRIDGE_INSTANCES
    BRIDGE_INSTANCES = bool(bridge_instances)


def segments2boxes(segments: list[np.ndarray]) -> np.ndarray:
    """每个轮廓一个 xyxy 框（归一化坐标）。"""
    boxes = []
    for segment in segments:
        xs = segment[:, 0]
        ys = segment[:, 1]
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return np.array(boxes, dtype=np.float32)


def xyxy2xywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = boxes.copy()
    out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2
    out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = boxes.copy()
    half_w = boxes[:, 2] / 2
    half_h = boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 3] = boxes[:, 1] + half_h
    return out


def _union_xyxy(boxes: np.ndarray) -> np.ndarray:
    return np.array(
        [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()],
        dtype=np.float32,
    )


def _check_image(im_file: str) -> tuple[str, tuple[int, int]]:
    try:
        from ultralytics.data.utils import check_image

        return check_image(im_file)
    except ImportError:
        import cv2

        image = cv2.imread(im_file)
        if image is None:
            raise ValueError("image unreadable")
        height, width = image.shape[:2]
        return "", (height, width)


def verify_image_label(args: tuple) -> tuple | list:
    """与 Ultralytics ``verify_image_label`` 兼容；第 9 个参数 ``multipart`` 为 True 时解析 ``id=``。"""
    im_file, lb_file, prefix, keypoint, num_cls, nkpt, ndim, single_cls = args[:8]
    multipart = bool(args[8]) if len(args) > 8 else False
    nm = nf = ne = nc = 0
    msg = ""
    segments: list = []
    keypoints = None
    ids: list[int | None] = []
    try:
        msg, shape = _check_image(im_file)
        msg = f"{prefix}{msg}" if msg else ""
        if os.path.isfile(lb_file):
            nf = 1
            with open(lb_file, encoding="utf-8") as handle:
                rows = [line.split() for line in handle.read().strip().splitlines() if line.strip()]
            if not rows:
                ne = 1
                lb = np.zeros((0, 5), dtype=np.float32)
            elif any(len(row) > 6 for row in rows) and not keypoint:
                raw_text = Path(lb_file).read_text(encoding="utf-8")
                objects = parse_label(raw_text)
                if not objects:
                    ne = 1
                    lb = np.zeros((0, 5), dtype=np.float32)
                else:
                    height, width = int(shape[0]), int(shape[1])
                    merge_instances = multipart or any(item.get("id") is not None for item in objects)
                    if merge_instances:
                        grouped = instance_segment_polygons(
                            objects, width, height, bridge=BRIDGE_INSTANCES
                        )
                        segments = [points for _, points in grouped]
                        classes = np.array([cls_id for cls_id, _ in grouped], dtype=np.float32)
                    else:
                        segments = [np.asarray(item["points"], dtype=np.float32) for item in objects]
                        classes = np.array([int(item["cls"]) for item in objects], dtype=np.float32)
                    lb = np.concatenate((classes.reshape(-1, 1), segments2boxes(segments)), 1)
                    lb = np.array(lb, dtype=np.float32)
                    nl = len(lb)
                    if nl:
                        points = lb[:, 1:]
                        if points.max() > 1.01:
                            raise ValueError("non-normalized coordinates")
                        if (lb[:, 0] % 1 != 0).any():
                            raise ValueError("non-integer class")
                        max_cls = 0 if single_cls else lb[:, 0].max()
                        if max_cls >= num_cls:
                            raise ValueError("class out of range")
                    else:
                        ne = 1
                        lb = np.zeros((0, 5), dtype=np.float32)
            else:
                lb = np.array([[float(v) for v in row[:5]] for row in rows], dtype=np.float32)
        else:
            nm = 1
            lb = np.zeros((0, 5), dtype=np.float32)
        return im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg
    except Exception as error:
        nc = 1
        msg = f"{prefix}{im_file}: ignoring corrupt image/label: {error}"
        return [None, None, None, None, None, nm, nf, ne, nc, msg]


def objects_from_result(result, *, assign_ids: bool = True) -> list[dict]:
    """把 ``YOLO.predict`` 的分割结果写成带可选 ``id=`` 的轮廓列表（与标注格式一致）。"""
    try:
        from tools.label.instances import make_object
    except ImportError:
        from instances import make_object

    if result.masks is None or result.boxes is None:
        return []
    classes = result.boxes.cls.cpu().numpy().astype(int)
    polygons = result.masks.xyn
    objects = []
    for index, (class_id, polygon) in enumerate(zip(classes, polygons)):
        if polygon is None or len(polygon) < 3:
            continue
        points = [[float(x), float(y)] for x, y in polygon]
        instance_id = (index + 1) if assign_ids else None
        objects.append(make_object(int(class_id), points, instance_id))
    return objects


def write_segment_label(path: os.PathLike | str, result, *, assign_ids: bool = True) -> int:
    """推理结果保存为分割标签文件（默认每个检出 ``id=1,2,...``）。"""
    try:
        from tools.label.instances import format_label
    except ImportError:
        from instances import format_label

    objects = objects_from_result(result, assign_ids=assign_ids)
    text = format_label(objects)
    Path(path).write_text(text, encoding="utf-8")
    return len(objects)


def load_training_objects(label_path: os.PathLike | str) -> list[dict]:
    """从标签文件读取编辑器/训练共用的轮廓列表。"""
    return parse_label(Path(label_path).read_text())


def instance_summary(objects: list[dict], width: int, height: int) -> list[dict]:
    """返回不含 ``mask`` 的实例摘要，供编辑器画合成框。"""
    summary = []
    for item in build_instances(objects, width, height):
        summary.append(
            {
                "cls": item["cls"],
                "id": item["id"],
                "parts": item["parts"],
                "bbox": item["bbox"],
            }
        )
    return summary


def apply_ultralytics_patch() -> bool:
    """给当前进程的 Ultralytics 打上 multipart 标签解析补丁。"""
    try:
        from itertools import repeat

        import ultralytics.data.dataset as dataset_mod
        import ultralytics.data.utils as utils_mod
    except ImportError:
        return False

    utils_mod.verify_image_label = verify_image_label

    original_verify_args = dataset_mod.YOLODataset.verify_args

    def verify_args(self):  # type: ignore[no-untyped-def]
        from itertools import repeat

        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        return verify_image_label, zip(
            self.im_files,
            self.label_files,
            repeat(self.prefix),
            repeat(self.use_keypoints),
            repeat(self.data.get("bg_class_idx") or len(self.data["names"])),
            repeat(nkpt),
            repeat(ndim),
            repeat(self.single_cls),
            repeat(bool(self.use_segments)),
        )

    dataset_mod.YOLODataset.verify_args = verify_args  # type: ignore[method-assign]
    dataset_mod.YOLODataset._multipart_verify_args_backup = original_verify_args  # type: ignore[attr-defined]
    return True