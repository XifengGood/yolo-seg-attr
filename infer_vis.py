"""Inference & visualization script for 5-class 2-attribute YOLO11-seg (.pt or .onnx).

Usage:
  # Run on a folder of images (or a single image)
  .\\.env\\python.exe infer_vis.py --weights runs\\attr_seg\\yolo11m_768\\weights\\best.pt --source data\\yolo\\images\\val --limit 12 --out runs\\vis
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils import nms, ops

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import attr_seg  # noqa: E402, F401

DEFAULT_CLASS_NAMES = ["bag", "box", "mail", "bubble_bag", "bubble_box", "vacuum_bag"]
ATTR_NAMES = ["broken", "roll"]
# Distinct BGR colors for up to 6 classes
CLASS_COLORS = [
    (235, 110, 70),   # bag
    (80, 210, 90),    # box
    (60, 200, 250),   # mail
    (240, 180, 60),   # bubble_bag
    (220, 90, 230),   # bubble_box
    (180, 230, 80),   # vacuum_bag
]


def parse_args():
    ap = argparse.ArgumentParser(description="Inference & visualization for 5-class 2-attribute segmentation")
    ap.add_argument("--weights", required=True, help="Path to .pt or .onnx model")
    ap.add_argument("--source", required=True, help="Image file or directory")
    ap.add_argument("--out", default=str(ROOT / "runs" / "vis"), help="Output directory")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    ap.add_argument("--no-agnostic", action="store_true", help="Disable class-agnostic NMS")
    ap.add_argument("--broken-thr", type=float, default=0.78, help="Threshold for broken=True")
    ap.add_argument("--roll-thr", type=float, default=0.92, help="Threshold for roll=True")
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    ap.add_argument("--save-json", action="store_true", help="Also save predictions.json")
    return ap.parse_args()


def letterbox(img: np.ndarray, new_size: int = 768, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_size - nw) / 2, (new_size - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


class Runner:
    """Unified inference wrapper for PyTorch (.pt) and ONNXRuntime (.onnx)."""

    def __init__(self, weights: Path, device: str):
        self.is_onnx = weights.suffix.lower() == ".onnx"
        self.nm = 32
        if self.is_onnx:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(weights), providers=providers)
            self.input_name = self.sess.get_inputs()[0].name
            out0_ch = int(self.sess.get_outputs()[0].shape[1])
            self.nc = out0_ch - 4 - self.nm - len(ATTR_NAMES)
            self.class_names = DEFAULT_CLASS_NAMES[: self.nc]
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(f"cuda:{device}" if torch.cuda.is_available() and device != "cpu" else "cpu")
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            self.model = (ckpt.get("ema") or ckpt["model"]).float().to(self.device).eval()
            self.model.fuse()
            names = getattr(self.model, "names", None)
            if isinstance(names, dict) and names:
                self.class_names = [names[i] for i in sorted(names.keys())]
            else:
                self.class_names = DEFAULT_CLASS_NAMES[: int(self.model.model[-1].nc)]
            self.nc = len(self.class_names)
            if self.device.type == "cuda":
                self.model.half()

    @torch.no_grad()
    def predict(self, img_bgr: np.ndarray, imgsz: int, conf: float, iou: float, agnostic: bool = True):
        lb, _, _ = letterbox(img_bgr, imgsz)
        x = lb[:, :, ::-1].transpose(2, 0, 1).copy()  # BGR -> RGB, CHW
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0

        t0 = time.perf_counter()
        if self.is_onnx:
            out0, out1 = self.sess.run(None, {self.input_name: x[None]})
            preds = torch.from_numpy(out0)
            proto = torch.from_numpy(out1)
        else:
            xt = torch.from_numpy(x[None]).to(self.device)
            if self.device.type == "cuda":
                xt = xt.half()
            raw = self.model(xt)
            # eval mode returns ((output0, proto), raw_dict)
            preds, proto = raw[0] if isinstance(raw[0], tuple) else raw
            preds, proto = preds.float(), proto.float()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        det = nms.non_max_suppression(preds, conf_thres=conf, iou_thres=iou, nc=self.nc, agnostic=agnostic, max_det=300)[0]
        if len(det) == 0:
            return [], ms

        boxes = det[:, :4]
        scores = det[:, 4]
        cls_ids = det[:, 5].long()
        mask_coeff = det[:, 6 : 6 + self.nm]
        attr_probs = det[:, 6 + self.nm :]

        # Decode masks in letterbox space, then crop/resize back to original image shape
        masks_lb = ops.process_mask_native(proto[0], mask_coeff, boxes, lb.shape[:2])
        masks_ori = ops.scale_masks(masks_lb[None], img_bgr.shape[:2])[0] > 0.5
        boxes_ori = ops.scale_boxes(lb.shape[:2], boxes.clone(), img_bgr.shape[:2])

        results = []
        for i in range(len(det)):
            results.append({
                "cls": int(cls_ids[i].item()),
                "name": self.class_names[int(cls_ids[i].item())],
                "conf": float(scores[i].item()),
                "bbox": boxes_ori[i].cpu().numpy().tolist(),
                "mask": masks_ori[i].cpu().numpy().astype(np.uint8),
                "broken_prob": float(attr_probs[i, 0].item()),
                "roll_prob": float(attr_probs[i, 1].item()),
            })
        return results, ms


def draw_predictions(img_bgr: np.ndarray, preds: list[dict], broken_thr: float, roll_thr: float) -> np.ndarray:
    vis = img_bgr.copy()
    overlay = img_bgr.copy()

    for p in preds:
        c = p["cls"]
        color = CLASS_COLORS[c % len(CLASS_COLORS)]
        mask = p["mask"]
        overlay[mask > 0] = color

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    for p in preds:
        x1, y1, x2, y2 = [int(round(v)) for v in p["bbox"]]
        color = CLASS_COLORS[p["cls"] % len(CLASS_COLORS)]
        is_brk = p["broken_prob"] >= broken_thr
        is_roll = p["roll_prob"] >= roll_thr

        # Highlight border in red/orange if broken or roll triggered
        if is_brk:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        elif is_roll:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)

        tag = f"{p['name']} {p['conf']:.2f}"
        if is_brk:
            tag += f" | BRK:{p['broken_prob']:.2f}"
        if is_roll:
            tag += f" | ROLL:{p['roll_prob']:.2f}"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty = max(th + 6, y1)
        bg = (0, 0, 200) if is_brk else ((0, 130, 220) if is_roll else color)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), bg, -1)
        cv2.putText(vis, tag, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    return vis


def main():
    args = parse_args()
    src = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if src.is_file():
        files = [src]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
    if args.limit > 0:
        files = files[: args.limit]
    assert files, f"No images found at {src}"

    runner = Runner(Path(args.weights), args.device)
    times = []
    json_records = []

    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        preds, ms = runner.predict(img, args.imgsz, args.conf, args.iou, agnostic=not args.no_agnostic)
        times.append(ms)
        vis = draw_predictions(img, preds, args.broken_thr, args.roll_thr)
        cv2.imwrite(str(out_dir / p.name), vis)

        if args.save_json:
            json_records.append({
                "image": p.name,
                "inference_ms": round(ms, 2),
                "detections": [
                    {
                        "name": d["name"],
                        "conf": round(d["conf"], 4),
                        "bbox": [round(v, 1) for v in d["bbox"]],
                        "broken_prob": round(d["broken_prob"], 4),
                        "broken": d["broken_prob"] >= args.broken_thr,
                        "roll_prob": round(d["roll_prob"], 4),
                        "roll": d["roll_prob"] >= args.roll_thr,
                    }
                    for d in preds
                ],
            })

    if args.save_json:
        (out_dir / "predictions.json").write_text(json.dumps(json_records, ensure_ascii=False, indent=2), encoding="utf-8")

    avg_ms = sum(times[1:]) / max(len(times) - 1, 1) if len(times) > 1 else (times[0] if times else 0.0)
    print(f"Processed {len(files)} images -> {out_dir} | avg forward: {avg_ms:.2f} ms")


if __name__ == "__main__":
    main()
