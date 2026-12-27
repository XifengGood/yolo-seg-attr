#!/usr/bin/env python3
"""实例标签解析与训练加载的冒烟测试。"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


instances = _load("instances")
yolo_loader = _load("yolo_loader")


class InstanceLabelTests(unittest.TestCase):
    def test_roundtrip_check_detection_broken_roll(self) -> None:
        text = "3 0 1 0.10 0.10 0.20 0.10 0.20 0.20 0.10 0.20\n"
        loaded = instances.parse_label(text)
        self.assertEqual(len(loaded), 1)
        self.assertFalse(loaded[0]["broken"])
        self.assertTrue(loaded[0]["roll"])
        roundtrip = instances.format_label(loaded)
        loaded2 = instances.parse_label(roundtrip)
        self.assertTrue(loaded2[0]["roll"])

    def test_roundtrip_main_detection_occ_column(self) -> None:
        text = (
            "11 0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"
            "1 1 0.3 0.3 0.4 0.3 0.35 0.45\n"
        )
        loaded = instances.parse_label(text)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["occ"], 0.0)
        self.assertEqual(loaded[1]["occ"], 1.0)
        self.assertAlmostEqual(loaded[0]["points"][0][0], 0.1)
        roundtrip = instances.format_label(loaded)
        self.assertEqual(len(instances.parse_label(roundtrip)), 2)

    def test_roundtrip_with_instance_id(self) -> None:
        objects = [
            instances.make_object(1, [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]], 3),
            instances.make_object(1, [[0.6, 0.6], [0.7, 0.6], [0.7, 0.7]], 3),
            instances.make_object(2, [[0.3, 0.3], [0.4, 0.3], [0.35, 0.45]], None),
        ]
        text = instances.format_label(objects)
        loaded = instances.parse_label(text)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded[0]["id"], 3)
        self.assertEqual(loaded[2].get("id"), None)

    def test_build_instances_merge_mask_bbox(self) -> None:
        objects = [
            instances.make_object(0, [[0.05, 0.4], [0.15, 0.4], [0.15, 0.6], [0.05, 0.6]], 1),
            instances.make_object(0, [[0.85, 0.4], [0.95, 0.4], [0.95, 0.6], [0.85, 0.6]], 1),
        ]
        built = instances.build_instances(objects, 100, 100)
        self.assertEqual(len(built), 1)
        self.assertEqual(built[0]["parts"], 2)
        x1, y1, x2, y2 = built[0]["bbox"]
        self.assertLess(x1, 0.2)
        self.assertGreater(x2, 0.8)

    def test_clip_keeps_surviving_part(self) -> None:
        objects = [
            instances.make_object(0, [[0.05, 0.45], [0.15, 0.45], [0.15, 0.55], [0.05, 0.55]], 7),
            instances.make_object(0, [[0.85, 0.45], [0.95, 0.45], [0.95, 0.55], [0.85, 0.55]], 7),
        ]
        clipped = instances.clip_polygons(objects, (0.0, 0.0, 0.5, 1.0))
        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped[0]["id"], 7)
        summary = yolo_loader.instance_summary(clipped, 200, 200)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["parts"], 1)

    def test_mosaic_offsets_instance_ids(self) -> None:
        tile_a = [instances.make_object(0, [[0.1, 0.1], [0.2, 0.1], [0.15, 0.2]], 1)]
        tile_b = [instances.make_object(0, [[0.1, 0.1], [0.2, 0.1], [0.15, 0.2]], 1)]
        merged = instances.mosaic_labels([(tile_a, (0, 0, 0.5, 1)), (tile_b, (0.5, 0, 1, 1))])
        ids = sorted(item["id"] for item in merged if item.get("id") is not None)
        self.assertEqual(ids, [1, 3])

    def test_verify_image_label_groups_rows(self) -> None:
        label = "\n".join(
            [
                "0 0.10 0.10 0.20 0.10 0.20 0.20 0.10 0.20",
                "0 id=1 0.70 0.10 0.80 0.10 0.80 0.20 0.70 0.20",
                "0 id=1 0.70 0.80 0.80 0.80 0.80 0.90 0.70 0.90",
            ]
        ) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            im_path = Path(folder) / "img.jpg"
            lb_path = Path(folder) / "img.txt"
            im_path.write_bytes(b"\xff\xd8\xff\xd9")
            lb_path.write_text(label, encoding="utf-8")
            try:
                import cv2

                image = np.zeros((100, 100, 3), dtype=np.uint8)
                cv2.imwrite(str(im_path), image)
            except Exception:
                self.skipTest("opencv unavailable")
            args = (str(im_path), str(lb_path), "", False, 5, 0, 2, False, True)
            result = yolo_loader.verify_image_label(args)
            self.assertIsInstance(result, tuple)
            _, lb, _, segments, _, _, nf, _, _, _ = result
            self.assertEqual(nf, 1)
            self.assertEqual(len(lb), 2)
            self.assertIsInstance(segments[0], np.ndarray)
            self.assertIsInstance(segments[1], np.ndarray)
            self.assertEqual(segments[0].ndim, 2)
            from ultralytics.utils.ops import resample_segments

            resample_segments([segments[1].copy()], n=32)


if __name__ == "__main__":
    unittest.main()