"""Segmentation + attribute loss extending Ultralytics v8SegmentationLoss."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8SegmentationLoss


class AttrSegmentationLoss(v8SegmentationLoss):
    """Joint loss: box + seg + cls + dfl + attr (weighted BCE on positive TAL anchors).

    Attribute labels in `batch["attrs"]` have shape `(N_gt, na)` with values:
      0.0 -> negative
      1.0 -> positive
     -1.0 -> ignore (masked out from loss)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        attr_gain: float = 1.0,
        attr_pos_weight: tuple[float, ...] = (15.0, 15.0),
    ):
        super().__init__(model, tal_topk, tal_topk2)
        self.attr_gain = float(attr_gain)
        self.attr_pos_weight = torch.tensor(attr_pos_weight, dtype=torch.float32, device=self.device)
        # Replace unused semantic slot (YOLO11-seg has no semantic head) with attr_loss
        self.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "attr_loss")

    def loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pred_masks = preds["mask_coefficient"].permute(0, 2, 1).contiguous()
        pred_attrs = preds["attrs"].permute(0, 2, 1).contiguous()  # (B, N_anchors, na)
        proto = preds["proto"]
        if isinstance(proto, tuple) and len(proto) == 2:
            proto, _ = proto

        loss = torch.zeros(5, device=self.device)  # box, seg, cls, dfl, attr
        (fg_mask, target_gt_idx, target_bboxes, _, _), det_loss, _ = self.get_assigned_targets_and_loss(preds, batch)
        loss[0], loss[2], loss[3] = det_loss[0], det_loss[1], det_loss[2]

        batch_size, _, mask_h, mask_w = proto.shape
        if fg_mask.sum():
            # 1. Segmentation mask loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):
                proto = F.interpolate(proto, masks.shape[-2:], mode="bilinear", align_corners=False)

            imgsz = (
                torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_masks.dtype) * self.stride[0]
            )
            loss[1] = self.calculate_segmentation_loss(
                fg_mask,
                masks,
                target_gt_idx,
                target_bboxes,
                batch["batch_idx"].view(-1, 1),
                proto,
                pred_masks,
                imgsz,
            )

            # 2. Attribute loss on TAL-assigned foreground anchors
            gt_attrs = batch.get("attrs")
            if gt_attrs is not None and gt_attrs.numel():
                gt_attrs = gt_attrs.to(self.device).float()
                b, a = fg_mask.nonzero(as_tuple=True)
                n_obj = torch.bincount(batch["batch_idx"].view(-1).long().to(b.device), minlength=batch_size)
                flat_idx = target_gt_idx[b, a] + (n_obj.cumsum(0) - n_obj)[b]
                target_attrs = gt_attrs[flat_idx]  # (N_fg, na)
                pred_fg_attrs = pred_attrs[b, a]   # (N_fg, na)

                valid = target_attrs >= 0
                if valid.any():
                    pos_w = self.attr_pos_weight.to(device=self.device, dtype=pred_fg_attrs.dtype)
                    bce = F.binary_cross_entropy_with_logits(
                        pred_fg_attrs,
                        target_attrs.clamp(0.0, 1.0),
                        pos_weight=pos_w,
                        reduction="none",
                    )
                    loss[4] = (bce * valid.to(bce.dtype)).sum() / valid.sum().clamp(min=1)
                else:
                    loss[4].add_((pred_attrs * 0).sum())
            else:
                loss[4].add_((pred_attrs * 0).sum())
        else:
            loss[1].add_((proto * 0).sum() + (pred_masks * 0).sum())
            loss[4].add_((pred_attrs * 0).sum())

        loss[1].mul_(self.hyp.box)
        loss[4].mul_(self.attr_gain)
        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))
