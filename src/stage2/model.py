"""Stage 2 4-channel RGBM multi-task attribute network and ONNX wrapper."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as M

from src.stage2.schema import NUM_MAT, NUM_PKG


def _make_4ch_conv(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3].copy_(old_conv.weight)
        new_conv.weight[:, 3:4].zero_()
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


class Stage2AttrNet(nn.Module):
    """4-channel RGBM backbone with LayerNorm + Dropout + 5 attribute heads."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.drop_rate = drop_rate

        if backbone_name == "convnext_tiny":
            w = M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            base = M.convnext_tiny(weights=w)
            base.features[0][0] = _make_4ch_conv(base.features[0][0])
            self.stem = base.features[0][0]
            self.features = base.features
            self.avgpool = base.avgpool
            self.feat_dim = 768
            self._mode = "features_pool"
        elif backbone_name == "resnet34":
            w = M.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            base = M.resnet34(weights=w)
            base.conv1 = _make_4ch_conv(base.conv1)
            self.stem = base.conv1
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            self.avgpool = base.avgpool
            self.feat_dim = 512
            self._mode = "features_pool"
        elif backbone_name == "resnet18":
            w = M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base = M.resnet18(weights=w)
            base.conv1 = _make_4ch_conv(base.conv1)
            self.stem = base.conv1
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            self.avgpool = base.avgpool
            self.feat_dim = 512
            self._mode = "features_pool"
        elif backbone_name == "efficientnet_b0":
            w = M.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = M.efficientnet_b0(weights=w)
            base.features[0][0] = _make_4ch_conv(base.features[0][0])
            self.stem = base.features[0][0]
            self.features = base.features
            self.avgpool = base.avgpool
            self.feat_dim = 1280
            self._mode = "features_pool"
        elif backbone_name == "mobilenet_v3_large":
            w = M.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            base = M.mobilenet_v3_large(weights=w)
            base.features[0][0] = _make_4ch_conv(base.features[0][0])
            self.stem = base.features[0][0]
            self.features = base.features
            self.avgpool = base.avgpool
            self.feat_dim = 960
            self._mode = "features_pool"
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name!r}")

        self.norm = nn.LayerNorm(self.feat_dim)
        self.drop = nn.Dropout(p=drop_rate)
        self.pkg_head = nn.Linear(self.feat_dim, NUM_PKG)
        self.mat_head = nn.Linear(self.feat_dim, NUM_MAT)
        self.occ_head = nn.Linear(self.feat_dim, 1)
        self.dmg_head = nn.Linear(self.feat_dim, 1)
        self.def_head = nn.Linear(self.feat_dim, 1)

    def head_modules(self) -> list[nn.Module]:
        return [self.norm, self.drop, self.pkg_head, self.mat_head, self.occ_head, self.dmg_head, self.def_head]

    def param_groups(self, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
        """Differential LR groups: backbone trunk at lr * mult; stem + heads at lr."""
        head_ids = {id(p) for m in self.head_modules() for p in m.parameters()}
        stem_ids = {id(p) for p in self.stem.parameters()}
        hi_ids = head_ids | stem_ids

        backbone_decay, backbone_nodecay = [], []
        hi_decay, hi_nodecay = [], []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (p.ndim <= 1) or name.endswith(".bias")
            if id(p) in hi_ids:
                (hi_nodecay if no_decay else hi_decay).append(p)
            else:
                (backbone_nodecay if no_decay else backbone_decay).append(p)

        return [
            {"params": backbone_decay, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
            {"params": backbone_nodecay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0},
            {"params": hi_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": hi_nodecay, "lr": lr, "weight_decay": 0.0},
        ]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = self.avgpool(feat)
        feat = torch.flatten(feat, 1)
        feat = self.norm(feat)
        feat = self.drop(feat)
        return feat

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.forward_features(x)
        return {
            "package_type": self.pkg_head(feat),
            "material_type": self.mat_head(feat),
            "occluded": self.occ_head(feat).squeeze(-1),
            "damage": self.dmg_head(feat).squeeze(-1),
            "deformed": self.def_head(feat).squeeze(-1),
        }


class Stage2OnnxWrapper(nn.Module):
    """Exports concatenated (B, 15) logits tensor: [pkg:5, mat:7, occ:1, dmg:1, def:1]."""

    def __init__(self, model: Stage2AttrNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return torch.cat(
            [
                out["package_type"],
                out["material_type"],
                out["occluded"].unsqueeze(-1),
                out["damage"].unsqueeze(-1),
                out["deformed"].unsqueeze(-1),
            ],
            dim=-1,
        )
