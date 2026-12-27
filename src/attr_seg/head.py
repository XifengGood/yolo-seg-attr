"""Attribute-aware Segment head extending Ultralytics Segment with a parallel attribute branch."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Segment


class AttrSegment(Segment):
    """YOLO Segment head + parallel per-anchor attribute head (e.g. broken, roll).

    Inference output per anchor: [dbox (4), cls_probs (nc), mask_coeff (nm), attr_probs (na)].
    Because `non_max_suppression(..., nc=self.nc)` keeps all channels after `4 + nc` in `extra`,
    attribute probabilities survive NMS automatically with negligible overhead (<0.3 ms) and
    export cleanly to ONNX / TensorRT without custom ops.
    """

    def __init__(
        self,
        nc: int = 5,
        nm: int = 32,
        npr: int = 256,
        na: int = 2,
        reg_max: int = 16,
        end2end: bool = False,
        ch: list[int] | tuple[int, ...] = (),
        attr_prior: float = 0.02,
    ):
        super().__init__(nc=nc, nm=nm, npr=npr, reg_max=reg_max, end2end=end2end, ch=ch)
        self.na = na
        self.attr_prior = attr_prior
        c5 = max(ch[0] // 4, 64)
        self.cv5 = nn.ModuleList(
            nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.na, 1)) for x in ch
        )
        if end2end:
            self.one2one_cv5 = copy.deepcopy(self.cv5)

    @classmethod
    def from_segment(cls, seg: Segment, na: int = 2, attr_prior: float = 0.02) -> "AttrSegment":
        """Upgrade an existing Ultralytics Segment head to AttrSegment, preserving all weights."""
        ch = tuple(m[0].conv.in_channels for m in seg.cv2)
        end2end = getattr(seg, "one2one_cv2", None) is not None
        head = cls(
            nc=seg.nc,
            nm=seg.nm,
            npr=seg.npr,
            na=na,
            reg_max=seg.reg_max,
            end2end=end2end,
            ch=ch,
            attr_prior=attr_prior,
        )
        # Copy module metadata expected by Ultralytics DetectionModel
        head.i = getattr(seg, "i", -1)
        head.f = getattr(seg, "f", -1)
        head.type = f"{cls.__module__}.{cls.__name__}"
        head.stride = seg.stride.clone()
        head.inplace = seg.inplace
        head.dynamic = seg.dynamic
        head.export = seg.export
        head.format = seg.format

        # Preserve all pretrained Segment weights (box, cls, mask, proto, dfl)
        head.cv2.load_state_dict(seg.cv2.state_dict())
        head.cv3.load_state_dict(seg.cv3.state_dict())
        head.cv4.load_state_dict(seg.cv4.state_dict())
        head.proto.load_state_dict(seg.proto.state_dict())
        head.dfl.load_state_dict(seg.dfl.state_dict())
        if end2end:
            head.one2one_cv2.load_state_dict(seg.one2one_cv2.state_dict())
            head.one2one_cv3.load_state_dict(seg.one2one_cv3.state_dict())
            head.one2one_cv4.load_state_dict(seg.one2one_cv4.state_dict())

        head._init_attr_bias()
        return head

    def _init_attr_bias(self):
        prior_bias = math.log(self.attr_prior / (1.0 - self.attr_prior))
        heads = [self.cv5] + ([self.one2one_cv5] if getattr(self, "one2one_cv5", None) is not None else [])
        for h in heads:
            for branch in h:
                branch[-1].bias.data.fill_(prior_bias)

    def bias_init(self):
        super().bias_init()
        self._init_attr_bias()

    @property
    def one2many(self):
        d = super().one2many
        d["attr_head"] = self.cv5
        return d

    @property
    def one2one(self):
        d = super().one2one
        d["attr_head"] = self.one2one_cv5
        return d

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: nn.Module,
        cls_head: nn.Module,
        mask_head: nn.Module,
        attr_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        preds = super().forward_head(x, box_head, cls_head, mask_head)
        if attr_head is not None:
            preds["attrs"] = self._cat_levels(attr_head, x, self.na)
        return preds

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        preds = super()._inference(x)
        return torch.cat([preds, x["attrs"].sigmoid()], dim=1)
