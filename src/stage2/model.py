"""Stage 2 4-channel RGBM multi-task attribute network and ONNX wrapper."""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as M

from src.stage2.schema import NUM_MAT, NUM_PKG


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    """Explicit matmul attention (100% ONNX opset 17 compatible)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _DinoMlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _DinoBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim, int(dim * mlp_ratio))
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DinoPatchEmbed(nn.Module):
    def __init__(self, in_chans: int = 3, embed_dim: int = 384, patch_size: int = 14) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2ViT(nn.Module):
    """Pure-PyTorch DINOv2 ViT with register tokens, 4-ch RGBM input, and mask-guided pooling.

    Matches `vit_small_patch14_reg4_dinov2.lvd142m` (Apache 2.0) keys 1:1.
    Returns concatenated [CLS, foreground-mask-pooled patch mean] of dim `2 * embed_dim`.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        num_reg_tokens: int = 4,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0, f"img_size {img_size} must be divisible by patch_size {patch_size}"
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_reg_tokens = num_reg_tokens
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size * self.grid_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.patch_embed = _DinoPatchEmbed(in_chans=3, embed_dim=embed_dim, patch_size=patch_size)
        self.blocks = nn.ModuleList([_DinoBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def load_timm_pretrained(self, ckpt_path: Path) -> None:
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        # Bicubic-interpolate patch pos_embed from pretrained grid (e.g. 37x37) to target grid (e.g. 16x16)
        pe = sd["pos_embed"]  # (1, N_old, D)
        n_old = pe.shape[1]
        g_old = int(round(math.sqrt(n_old)))
        assert g_old * g_old == n_old, f"Unexpected pos_embed length {n_old}"
        if g_old != self.grid_size:
            pe_2d = pe.reshape(1, g_old, g_old, -1).permute(0, 3, 1, 2).float()
            pe_new = F.interpolate(
                pe_2d,
                size=(self.grid_size, self.grid_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            sd["pos_embed"] = pe_new.permute(0, 2, 3, 1).reshape(1, self.grid_size * self.grid_size, -1).to(pe.dtype)
        self.load_state_dict(sd, strict=True)

    def enable_4ch_input(self) -> None:
        self.patch_embed.proj = _make_4ch_conv(self.patch_embed.proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # Mask channel (4th channel, values in [0, 1]) downsampled to patch grid
        mask_ch = x[:, 3:4]
        w = F.avg_pool2d(mask_ch, kernel_size=self.patch_size, stride=self.patch_size).flatten(1)  # (B, N)

        tok = self.patch_embed(x) + self.pos_embed
        cls = self.cls_token.expand(b, -1, -1)
        reg = self.reg_token.expand(b, -1, -1)
        tok = torch.cat([cls, reg, tok], dim=1)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)

        cls_out = tok[:, 0]
        patch_out = tok[:, 1 + self.num_reg_tokens :]

        # Foreground mask-weighted patch average (fallback to uniform mean if mask is empty)
        w_sum = w.sum(dim=1, keepdim=True)
        w_uni = torch.full_like(w, 1.0 / float(self.grid_size * self.grid_size))
        w_norm = torch.where(w_sum > 1e-4, w / w_sum.clamp(min=1e-4), w_uni)
        fg_out = (patch_out * w_norm.unsqueeze(-1)).sum(dim=1)
        return torch.cat([cls_out, fg_out], dim=-1)


def _resolve_local_ckpt(filename: str) -> Path:
    cands = []
    if os.environ.get("TORCH_HOME"):
        cands.append(Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / filename)
    root = Path(__file__).resolve().parents[2]
    cands.append(root / "models" / "torch_cache" / "hub" / "checkpoints" / filename)
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Pretrained checkpoint {filename!r} not found in: {[str(c) for c in cands]}"
    )


class _LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for (B, C, H, W) tensors (ONNX opset 17 clean)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _GRN(nn.Module):
    """Global Response Normalization for channels-last (B, H, W, C) tensors."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.sqrt((x * x).sum(dim=(1, 2), keepdim=True).clamp(min=1e-12))
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * nx) + self.bias + x


class _ConvNeXtV2Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.grn = _GRN(hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.fc2(x)
        return x


class _ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _ConvNeXtV2Mlp(dim, mlp_ratio=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        return shortcut + x


class _ConvNeXtV2Stage(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, depth: int, downsample: bool) -> None:
        super().__init__()
        if downsample:
            self.downsample = nn.Sequential(
                _LayerNorm2d(in_chs, eps=1e-6),
                nn.Conv2d(in_chs, out_chs, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[_ConvNeXtV2Block(out_chs) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.blocks(x)
        return x


class ConvNeXtV2Backbone(nn.Module):
    """Pure-PyTorch ConvNeXt V2 matching timm `convnextv2_tiny.fcmae_ft_in22k_in1k` keys."""

    def __init__(
        self,
        depths: tuple[int, ...] = (3, 3, 9, 3),
        dims: tuple[int, ...] = (96, 192, 384, 768),
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            _LayerNorm2d(dims[0], eps=1e-6),
        )
        stages = []
        prev_ch = dims[0]
        for i, (d, c) in enumerate(zip(depths, dims)):
            stages.append(_ConvNeXtV2Stage(prev_ch, c, depth=d, downsample=(i > 0)))
            prev_ch = c
        self.stages = nn.Sequential(*stages)
        self.head_norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.feat_dim = dims[-1]

    def load_timm_pretrained(self, ckpt_path: Path) -> None:
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        mapped = {}
        for k, v in sd.items():
            if k.startswith("head.fc."):
                continue
            if k.startswith("head.norm."):
                mapped["head_norm." + k[len("head.norm.") :]] = v
            else:
                mapped[k] = v
        self.load_state_dict(mapped, strict=True)

    def enable_4ch_input(self) -> None:
        self.stem[0] = _make_4ch_conv(self.stem[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = x.mean(dim=(-2, -1))
        x = self.head_norm(x)
        return x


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
    """4-channel RGBM backbone with LayerNorm + Dropout + 3 attribute heads."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        drop_rate: float = 0.2,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.drop_rate = drop_rate

        if backbone_name == "convnextv2_tiny":
            cnv2 = ConvNeXtV2Backbone(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768))
            if pretrained:
                ckpt_p = _resolve_local_ckpt("convnextv2_tiny_fcmae_in22k_in1k.bin")
                cnv2.load_timm_pretrained(ckpt_p)
            cnv2.enable_4ch_input()
            self.backbone = cnv2
            self.stem = cnv2.stem[0]
            self.feat_dim = cnv2.feat_dim
            self._mode = "backbone_direct"
        elif backbone_name == "dinov2_vits14_reg":
            vit = DinoV2ViT(
                img_size=img_size,
                patch_size=14,
                embed_dim=384,
                depth=12,
                num_heads=6,
                num_reg_tokens=4,
            )
            if pretrained:
                ckpt_p = _resolve_local_ckpt("dinov2_vits14_reg4_timm.bin")
                vit.load_timm_pretrained(ckpt_p)
            vit.enable_4ch_input()
            self.backbone = vit
            self.stem = vit.patch_embed.proj
            self.feat_dim = 384 * 2  # [CLS, mask-pooled foreground patch mean] = 768
            self._mode = "backbone_direct"
        elif backbone_name == "convnext_tiny":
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
        self.dmg_head = nn.Linear(self.feat_dim, 1)

    def head_modules(self) -> list[nn.Module]:
        return [self.norm, self.drop, self.pkg_head, self.mat_head, self.dmg_head]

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
        if self._mode == "backbone_direct":
            feat = self.backbone(x)
        else:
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
            "damage": self.dmg_head(feat).squeeze(-1),
        }


class Stage2OnnxWrapper(nn.Module):
    """Exports concatenated (B, 13) logits tensor: [pkg:5, mat:7, dmg:1]."""

    def __init__(self, model: Stage2AttrNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return torch.cat(
            [
                out["package_type"],
                out["material_type"],
                out["damage"].unsqueeze(-1),
            ],
            dim=-1,
        )
