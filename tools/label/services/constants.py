from __future__ import annotations

from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_color_image_name(name: str) -> bool:
    """标注工具只处理 RGB 彩色图，跳过 ``depth_img_*`` 与 ``depths/`` 下深度图。"""
    base = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return not base.startswith("depth_img_")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
# main_detection 扩展：cls 0..10 与 COCO 1..11 对齐；cls 11 = cage_plane；cls 12 = robot
CLASS_NAMES = {
    0: "bag",
    1: "box",
    2: "mail",
    3: "bubble_bag",
    4: "box_in_bag",
    5: "bubble_box",
    6: "object_round",
    7: "object_broken",
    8: "object_irregular",
    9: "debris",
    10: "object_special",
    11: "cage_plane",
    12: "robot",
}
CLASS_COLORS = {
    0: (0, 200, 255),
    1: (0, 220, 0),
    2: (255, 80, 0),
    3: (255, 180, 0),
    4: (180, 120, 255),
    5: (0, 180, 180),
    6: (255, 0, 180),
    7: (120, 120, 120),
    8: (200, 100, 50),
    9: (22, 115, 249),
    10: (255, 255, 0),
    11: (0, 255, 128),
    12: (255, 0, 255),
}
DATASET_NAME = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")

_PKG = Path(__file__).resolve().parent.parent
EDITOR_HTML = _PKG / "editor.html"