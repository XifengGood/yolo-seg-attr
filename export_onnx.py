"""Export trained 5-class 2-attribute YOLO11-seg (.pt) to simplified ONNX.

Output tensors:
  output0: (B, 43, N)  -> [cx, cy, w, h, cls(5), mask_coeff(32), attr_probs(2: broken, roll)]
  output1: (B, 32, H/4, W/4) -> mask prototypes

Usage:
  .\\.env\\python.exe export_onnx.py --weights runs\\attr_seg\\yolo11m_768\\weights\\best.pt --imgsz 768
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
import onnxslim
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import attr_seg  # noqa: E402, F401  (registers AttrSegment / AttrSegmentationModel for unpickling)


def parse_args():
    ap = argparse.ArgumentParser(description="Export 5-class 2-attribute YOLO11-seg to ONNX")
    ap.add_argument("--weights", required=True, help="Path to trained .pt weights")
    ap.add_argument("--out", default="", help="Output .onnx path (default: alongside weights)")
    ap.add_argument("--imgsz", type=int, default=768, help="Square input size")
    ap.add_argument("--batch", type=int, default=1, help="Export batch size")
    ap.add_argument("--dynamic", action="store_true", help="Enable dynamic batch axis")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-slim", action="store_true", help="Skip onnxslim graph simplification")
    return ap.parse_args()


def main():
    args = parse_args()
    w_path = Path(args.weights)
    out_path = Path(args.out) if args.out else w_path.with_suffix(".onnx")

    ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    model.fuse()

    head = model.model[-1]
    head.export = True
    head.dynamic = args.dynamic

    dummy = torch.zeros(args.batch, 3, args.imgsz, args.imgsz, dtype=torch.float32)
    with torch.no_grad():
        out0, out1 = model(dummy)
    print(f"PyTorch export forward OK: output0={tuple(out0.shape)}, output1={tuple(out1.shape)}")

    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            "images": {0: "batch"},
            "output0": {0: "batch"},
            "output1": {0: "batch"},
        }

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        opset_version=args.opset,
        input_names=["images"],
        output_names=["output0", "output1"],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        dynamo=False,
    )

    model_onnx = onnx.load(str(out_path))
    onnx.checker.check_model(model_onnx)
    if not args.no_slim:
        model_onnx = onnxslim.slim(model_onnx)
        onnx.save(model_onnx, str(out_path))
        onnx.checker.check_model(model_onnx)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved valid ONNX: {out_path} ({size_mb:.2f} MB)")

    # Optional numerical parity check if onnxruntime is installed
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        x_np = np.random.randn(args.batch, 3, args.imgsz, args.imgsz).astype(np.float32)
        with torch.no_grad():
            pt0, pt1 = model(torch.from_numpy(x_np))
        ort0, ort1 = sess.run(None, {"images": x_np})
        d0 = float(np.abs(pt0.numpy() - ort0).max())
        d1 = float(np.abs(pt1.numpy() - ort1).max())
        print(f"ONNXRuntime parity check max abs diff: output0={d0:.2e}, output1={d1:.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped numerical parity check (onnx.checker passed).")

    print("\n--- TensorRT FP16 conversion command (run on RTX 5060) ---")
    print(f"trtexec --onnx={out_path.name} --saveEngine={out_path.stem}_fp16.engine --fp16")


if __name__ == "__main__":
    main()
