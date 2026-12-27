"""Model, Validator, and Trainer for 5-class 2-attribute YOLO11-seg."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.nn.modules.head import Segment
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG, LOGGER, ops
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.torch_utils import unwrap_model

from .dataset import ATTR_NAMES, NUM_ATTRS, AttrYOLODataset
from .head import AttrSegment
from .loss import AttrSegmentationLoss


def compute_binary_ap_f1(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute exact Average Precision (AP) and best F1 / threshold for binary labels."""
    valid = y_true >= 0
    y_true = (y_true[valid] > 0.5).astype(np.int32)
    y_score = y_score[valid].astype(np.float64)
    n_pos = int(y_true.sum())
    if len(y_true) == 0 or n_pos == 0:
        return {"n": int(len(y_true)), "pos": n_pos, "ap": 0.0, "f1": 0.0, "p": 0.0, "r": 0.0, "thr": 0.5}

    order = np.argsort(-y_score)
    yt = y_true[order]
    ys = y_score[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1 - yt)
    rec = tp / n_pos
    prec = tp / np.maximum(tp + fp, 1)

    # Monotonic precision envelope for AP
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best = int(np.argmax(f1s))
    return {
        "n": int(len(y_true)),
        "pos": n_pos,
        "ap": ap,
        "f1": float(f1s[best]),
        "p": float(prec[best]),
        "r": float(rec[best]),
        "thr": float(ys[best]),
    }


class AttrSegmentationModel(SegmentationModel):
    """YOLO11-seg model whose Segment head is upgraded to AttrSegment."""

    def __init__(
        self,
        cfg: str | dict = "yolo11m-seg.yaml",
        ch: int = 3,
        nc: int | None = None,
        na: int = NUM_ATTRS,
        attr_gain: float = 1.0,
        attr_pos_weight: tuple[float, ...] = (15.0, 15.0),
        verbose: bool = True,
    ):
        self.na = na
        self.attr_gain = attr_gain
        self.attr_pos_weight = tuple(attr_pos_weight)
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        # Upgrade Segment head -> AttrSegment while preserving all initialized buffers/strides
        if isinstance(self.model[-1], Segment) and not isinstance(self.model[-1], AttrSegment):
            self.model[-1] = AttrSegment.from_segment(self.model[-1], na=self.na)

    def init_criterion(self):
        return AttrSegmentationLoss(
            self,
            attr_gain=getattr(self, "attr_gain", 1.0),
            attr_pos_weight=getattr(self, "attr_pos_weight", (15.0, 15.0)),
        )


class AttrSegmentationValidator(SegmentationValidator):
    """SegmentationValidator that also evaluates per-instance attributes on matched boxes."""

    def init_metrics(self, model: torch.nn.Module) -> None:
        super().init_metrics(model)
        self._attr_records: list[tuple[str, np.ndarray, np.ndarray]] = []
        inner = unwrap_model(model)
        while hasattr(inner, "model") and not isinstance(inner.model, torch.nn.Sequential):
            inner = inner.model
        self._nm = getattr(inner.model[-1], "nm", 32)

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        return AttrYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=self.args.rect,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(self.stride),
            pad=0.5,
            prefix="",
            task="segment",
            classes=self.args.classes,
            data=self.data,
            rfs_t=0.0,
        )

    def postprocess(self, preds: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = DetectionValidator.postprocess(self, preds[0])
        imgsz = [4 * x for x in proto.shape[2:]]
        nm = getattr(self, "_nm", 32)
        for i, pred in enumerate(preds):
            extra = pred.pop("extra")
            coefficient = extra[:, :nm]
            pred["attrs"] = extra[:, nm:]
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return preds

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        super().update_metrics(preds, batch)
        if "attrs" not in batch:
            return

        h, w = batch["img"].shape[2:]
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        b_idx = batch["batch_idx"].cpu()
        gt_boxes_all = batch["bboxes"].cpu()
        gt_attrs_all = batch["attrs"].cpu().numpy()
        im_files = batch["im_file"]

        for si, pred in enumerate(preds):
            mask = b_idx == si
            if not mask.any():
                continue
            gt_xyxy = ops.xywh2xyxy(gt_boxes_all[mask]) * scale
            gt_attrs = gt_attrs_all[mask.numpy()]
            p_boxes = pred["bboxes"].detach().cpu()
            p_conf = pred["conf"].detach().cpu()
            p_attrs = pred.get("attrs")
            if p_attrs is None or len(p_boxes) == 0:
                continue
            p_attrs = p_attrs.detach().cpu().numpy()

            # Greedy 1-to-1 match by IoU >= 0.5 (ordered by detection confidence)
            order = torch.argsort(p_conf, descending=True)
            iou = box_iou(p_boxes[order], gt_xyxy)  # (N_pred, N_gt)
            used_gt = set()
            src = Path(im_files[si]).stem.split("_")[0]
            for pi_idx in range(len(order)):
                best_gt = int(iou[pi_idx].argmax().item())
                if iou[pi_idx, best_gt].item() >= 0.5 and best_gt not in used_gt:
                    used_gt.add(best_gt)
                    orig_pi = int(order[pi_idx].item())
                    self._attr_records.append((src, gt_attrs[best_gt], p_attrs[orig_pi]))

    def get_stats(self) -> dict[str, Any]:
        stats = super().get_stats()
        if self._attr_records:
            y_true = np.stack([r[1] for r in self._attr_records], axis=0)
            y_score = np.stack([r[2] for r in self._attr_records], axis=0)
            parts = []
            aps = []
            for k, name in enumerate(ATTR_NAMES):
                m = compute_binary_ap_f1(y_true[:, k], y_score[:, k])
                stats[f"metrics/attr_AP_{name}"] = m["ap"]
                stats[f"metrics/attr_F1_{name}"] = m["f1"]
                aps.append(m["ap"])
                parts.append(f"{name}: AP={m['ap']:.3f} F1={m['f1']:.3f}@thr={m['thr']:.2f} (pos={m['pos']}/{m['n']})")
            # Joint fitness for best.pt selection: 70% det+seg mAP + 30% mean attribute AP
            seg_fit = (
                0.1 * stats.get("metrics/mAP50(B)", 0.0)
                + 0.4 * stats.get("metrics/mAP50-95(B)", 0.0)
                + 0.1 * stats.get("metrics/mAP50(M)", 0.0)
                + 0.4 * stats.get("metrics/mAP50-95(M)", 0.0)
            )
            stats["fitness"] = 0.7 * seg_fit + 0.3 * float(np.mean(aps))
            LOGGER.info(f"Attributes (matched IoU>=0.5) | " + " | ".join(parts) + f" | joint_fitness={stats['fitness']:.4f}")
        return stats


class AttrSegmentationTrainer(SegmentationTrainer):
    """SegmentationTrainer with AttrSegmentationModel, AttrYOLODataset (RFS), and AttrValidator."""

    model_cls = AttrSegmentationModel
    validator_cls = AttrSegmentationValidator

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks=None,
        *,
        attr_gain: float = 1.0,
        attr_pos_weight: tuple[float, ...] = (15.0, 15.0),
        rfs_t: float = 0.05,
        rfs_max: int = 5,
        pretrained_weights: str | None = None,
    ):
        self.attr_gain = attr_gain
        self.attr_pos_weight = tuple(attr_pos_weight)
        self.rfs_t = rfs_t
        self.rfs_max = rfs_max
        self.pretrained_weights = pretrained_weights
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        model = AttrSegmentationModel(
            cfg=cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            na=NUM_ATTRS,
            attr_gain=self.attr_gain,
            attr_pos_weight=self.attr_pos_weight,
            verbose=verbose,
        )
        # Load pretrained YOLO11-seg weights (backbone + neck + box/cls/mask/proto); cv5 stays freshly init
        w = weights or self.pretrained_weights
        if w:
            if isinstance(w, (str, Path)):
                ckpt = torch.load(w, map_location="cpu", weights_only=False)
                w_model = (ckpt.get("ema") or ckpt.get("model") or ckpt) if isinstance(ckpt, dict) else ckpt
                model.load(w_model)
            else:
                model.load(w)
            # Only re-init attr bias when transferring from vanilla YOLO-seg (without cv5)
            if not hasattr(w_model.model[-1], "cv5"):
                model.model[-1]._init_attr_bias()
        return model

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return AttrYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(gs),
            pad=0.0 if mode == "train" else 0.5,
            prefix="",
            task="segment",
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            rfs_t=self.rfs_t if mode == "train" else 0.0,
            rfs_max=self.rfs_max,
        )

    def get_validator(self):
        self.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "attr_loss")
        return AttrSegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks
        )
