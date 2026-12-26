"""Fair-LR SOTA 2025-2026 team runner (F01..F06) for PlantSeg binary lesion segmentation.

Assignments (effective batch = 8, seed = 42, Test 1,533 images strictly locked):
  Role P (Toan - heavy):  F01_EoMT, F02_SAM2_UNeXT, F03_FocalTransNet
  Role F (Thinh - light): F04_MK_UNet, F05_UGA_UNet, F06_Hyperbolic_UNet

All six models share the exact locked data splits (4,442 Train / 512 Monitor / 749 Val),
canonical 512x512 unweighted BCEWithLogits + SoftDice evaluation loss, native-resolution
g4_metrics at threshold 0.5, and checkpoint selection rule:
  ELIGIBLE:     max Validation Macro Dice among loss_gap < 0.10 and f1_gap < 0.10
  UNRESTRICTED: max Validation Macro Dice across all epochs
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gc
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from . import g17_uga_cache as uga
from . import g18_team as team
from . import team_packages as packages
from .g17_protocol import G4, ROOT, immutable_json
from .g4_continuation_models import mask2former_logits, query_targets, structure_loss as sam2_structure_loss
from .g4_data import MEAN as IMAGENET_MEAN, STD as IMAGENET_STD, PlantDataset, loader
from .g4_metrics import aggregate, counts, loss_parts
from .g4_train import resized
from .g7_crps import member_guard, require

VENDOR_ROOT = ROOT / "third_party/g17_recent"
WEIGHTS_ROOT = ROOT / "weights/g4_continuation"
MEDSAM_META = G4.saved_json(ROOT / "team/medsam.json")
SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
SAM2_SHA = "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b"
ANCHOR_CFG = dict(rin=3, rout=8, q_low=0.2, q_high=0.8, margin=0.3, lam_bg=0.25, min_pts=10)
FAIR_STUDY = "g18-team-v1"

FAIR_CONFIGS: dict[str, dict] = {
    "F01_EoMT": {
        "id": "F01_EoMT",
        "name": "EoMT (CVPR 2025 Highlight) / DINOv2-Large",
        "year": 2025,
        "venue": "CVPR 2025 Highlight",
        "role": "P",
        "vendor": "eomt",
        "repo": "https://github.com/tue-mps/eomt.git",
        "commit": "aa017c34afbe023de9462b17ae6067b52fef9867",
        "license": "MIT",
        "init": "pretrained_dinov2_large_reg4",
        "size": 518,
        "eval_size": 512,
        "batch": 1,
        "accumulation": 8,
        "optimizer": "AdamW",
        "lr": 1e-4,
        "min_lr": 1e-6,
        "llrd": 0.8,
        "weight_decay": 0.05,
        "warmup": 3,
        "epochs": 35,
        "patience": 10,
        "min_epochs": 12,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float16",
        "seed": 42,
        "threshold": 0.5,
        "loss": "EoMT MaskClassificationLoss (mask=5, dice=5, class=2, no_obj=0.1) across 4+1 layers",
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
    "F02_SAM2_UNeXT": {
        "id": "F02_SAM2_UNeXT",
        "name": "SAM2-UNeXT (arXiv 2025) / SAM2 Hiera-L + DINOv2-L",
        "year": 2025,
        "venue": "arXiv 2025",
        "role": "P",
        "vendor": "SAM2-UNeXT",
        "repo": "https://github.com/WZH0120/SAM2-UNeXT.git",
        "commit": "1a5e8eac9c9ae57d91814bbde41cb2a7f9bc47d1",
        "license": "Apache-2.0",
        "init": "pretrained_sam2_hiera_l_plus_frozen_dinov2_l",
        "size": 512,
        "eval_size": 512,
        "batch": 2,
        "accumulation": 4,
        "optimizer": "AdamW",
        "lr": 2e-4,
        "min_lr": 1e-6,
        "weight_decay": 5e-4,
        "warmup": 2,
        "epochs": 35,
        "patience": 10,
        "min_epochs": 12,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float16",
        "seed": 42,
        "threshold": 0.5,
        "loss": "Published structure loss (weighted BCE + weighted IoU)",
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
    "F03_FocalTransNet": {
        "id": "F03_FocalTransNet",
        "name": "FocalTransNet (2025, Fair-LR)",
        "year": 2025,
        "venue": "PubMed 2025",
        "role": "P",
        "vendor": "FocalTransNet",
        "repo": "https://github.com/nemanjajoe/FocalTransNet.git",
        "commit": "2e576487749b90e871096c15c628a0f3156e3ccb",
        "license": "MIT",
        "init": "scratch_seed42",
        "size": 512,
        "eval_size": 512,
        "batch": 2,
        "accumulation": 4,
        "optimizer": "AdamW",
        "lr": 3e-4,
        "min_lr": 1e-6,
        "weight_decay": 0.01,
        "warmup": 5,
        "epochs": 60,
        "patience": 15,
        "min_epochs": 25,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float16",
        "seed": 42,
        "threshold": 0.5,
        "loss": "ISIC 0.8 CE + 0.2 squared-denominator Dice; stage-four window 7 to 16",
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
    "F04_MK_UNet": {
        "id": "F04_MK_UNet",
        "name": "MK-UNet (ICCVW 2025, Author Fair-LR)",
        "year": 2025,
        "venue": "ICCVW 2025",
        "role": "F",
        "vendor": "MK-UNet",
        "repo": "https://github.com/SLDGroup/MK-UNet.git",
        "commit": "2fa8b230a057602539af7655203ad434bf56a5b6",
        "license": "BSD-3-Clause",
        "init": "scratch_seed42",
        "size": 512,
        "eval_size": 512,
        "batch": 8,
        "accumulation": 1,
        "optimizer": "AdamW",
        "lr": 5e-4,
        "min_lr": 1e-6,
        "weight_decay": 1e-4,
        "warmup": 3,
        "epochs": 80,
        "patience": 20,
        "min_epochs": 30,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float16",
        "seed": 42,
        "threshold": 0.5,
        "loss": "Author structure loss (weighted BCE + weighted IoU)",
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
    "F05_UGA_UNet": {
        "id": "F05_UGA_UNet",
        "name": "UGA-UNet (BIBM 2026, Fair-LR + BN)",
        "year": 2026,
        "venue": "BIBM 2026",
        "role": "F",
        "vendor": "UGA-UNet",
        "repo": "https://github.com/XuTeng-Stone/UGA-UNet.git",
        "commit": "a4ed4439abca224325543fef97f64df795886c30",
        "license": "MIT",
        "init": "scratch_seed42",
        "size": 512,
        "eval_size": 512,
        "batch": 4,
        "accumulation": 2,
        "optimizer": "AdamW",
        "lr": 3e-4,
        "min_lr": 1e-6,
        "weight_decay": 1e-4,
        "warmup": 3,
        "epochs": 80,
        "patience": 20,
        "min_epochs": 30,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float16",
        "seed": 42,
        "threshold": 0.5,
        "loss": "CE + Dice + ramped MedSAM Uncertainty-Guided Anchor Loss (alpha_max=0.1)",
        "anchor": ANCHOR_CFG,
        "alpha_max": 0.1,
        "anchor_warmup_fraction": 0.1,
        "prompts": uga.PROMPTS,
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
    "F06_Hyperbolic_UNet": {
        "id": "F06_Hyperbolic_UNet",
        "name": "Hyperbolic U-Net (PMLR 2026, Fair-LR)",
        "year": 2026,
        "venue": "PMLR 2026",
        "role": "F",
        "vendor": "Hyperbolic-U-Net",
        "repo": "https://github.com/swastishreya/Hyperbolic-U-Net.git",
        "commit": "bec504e2f4d198ee4c438579b86d72f9d8186d78",
        "license": "MIT",
        "init": "scratch_seed42",
        "size": 512,
        "eval_size": 512,
        "batch": 2,
        "accumulation": 4,
        "optimizer": "RiemannianAdam",
        "lr": 1e-3,
        "min_lr": 1e-5,
        "weight_decay": 1e-4,
        "warmup": 3,
        "epochs": 60,
        "patience": 15,
        "min_epochs": 25,
        "min_delta": 1e-4,
        "clip_grad_norm": 1.0,
        "amp": "float32",
        "seed": 42,
        "threshold": 0.5,
        "loss": "Author multiclass Dice + Focal (alpha=0.3, gamma=1.33) in FP32",
        "evaluation_loss": "per-image BCEWithLogits + Soft Dice at 512x512",
        "test_locked": True,
    },
}


def config_for(code: str) -> dict:
    require(code in FAIR_CONFIGS, f"Unknown Fair-SOTA code: {code}")
    cfg = json.loads(json.dumps(FAIR_CONFIGS[code]))
    cfg["benchmark_sha256"] = G4.EXPECTED_SHA
    return cfg


def curl_bin() -> str:
    return "curl.exe" if os.name == "nt" else "curl"


def raw_tensor(value):
    try:
        from hypll.tensors import ManifoldTensor
        return value.tensor if isinstance(value, ManifoldTensor) else value
    except ImportError:
        return value


def plain_state_hook(_model, state, _prefix, _metadata):
    for key, value in state.items():
        state[key] = raw_tensor(value)


def count_params(model: nn.Module) -> dict:
    seen = {}
    for param in model.parameters():
        p = raw_tensor(param)
        key = (p.device, p.untyped_storage().data_ptr(), p.storage_offset(), tuple(p.shape), p.stride())
        size, trainable = seen.get(key, (p.numel(), False))
        seen[key] = (size, trainable or p.requires_grad)
    return {
        "parameters": sum(n for n, _ in seen.values()),
        "trainable": sum(n for n, t in seen.values() if t),
    }


def undo_imagenet_norm(x: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = IMAGENET_STD.to(device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def isic_loss(raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    truth = F.one_hot(target.long(), 2).movedim(-1, 1).float()
    prob = raw.float().softmax(1)
    axes = (0, 2, 3)
    dice = (2.0 * (prob * truth).sum(axes) + 1e-5) / ((prob.square() + truth.square()).sum(axes) + 1e-5)
    return 0.8 * F.cross_entropy(raw.float(), target.long()) + 0.2 * (1.0 - dice.mean())


def ensure_pip_package(import_name: str, pip_args: list[str]) -> None:
    if importlib.util.find_spec(import_name) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", *pip_args], check=True)


def ensure_extra_deps(code: str) -> None:
    if code == "F02_SAM2_UNeXT":
        ensure_pip_package("hydra", ["hydra-core==1.3.2"])
        ensure_pip_package("iopath", ["iopath>=0.1.10"])
    elif code == "F06_Hyperbolic_UNet":
        if importlib.util.find_spec("hypll") is None or importlib.util.find_spec("kornia") is None:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "team-hyperbolic-requirements.txt")],
                check=True,
            )


def download_verified(url: str, target: Path, expected_sha: str, label: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        part = target.with_suffix(target.suffix + ".part")
        if not part.exists() or G4.digest(part) != expected_sha:
            subprocess.run(
                [curl_bin(), "--fail", "--location", "--retry", "3", "--continue-at", "-",
                 "--output", str(part), url],
                check=True,
            )
        require(G4.digest(part) == expected_sha, f"{label} SHA-256 mismatch: {part}")
        part.replace(target)
    require(G4.digest(target) == expected_sha, f"{label} SHA-256 mismatch: {target}")
    return target


def audit_vendor_repo(cfg: dict) -> str:
    source = VENDOR_ROOT / cfg["vendor"]
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", cfg["repo"], str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", cfg["commit"]], check=True)
    sha = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "-uno"], text=True)
    require(sha == cfg["commit"] and not status.strip(), f"Vendor repo mismatch: {source}")
    lic = source / "LICENSE"
    require(lic.is_file(), f"Missing LICENSE file in {source}")
    return G4.digest(lic)


def fetch_assets(code: str) -> str:
    cfg = config_for(code)
    ensure_extra_deps(code)
    lic_sha = audit_vendor_repo(cfg)
    if code == "F02_SAM2_UNeXT":
        download_verified(SAM2_URL, WEIGHTS_ROOT / "sam2_hiera_large.pt", SAM2_SHA, "SAM2 Hiera-L")
    elif code == "F05_UGA_UNet":
        folder = VENDOR_ROOT / "MedSAM"
        folder.mkdir(parents=True, exist_ok=True)
        store = f"https://huggingface.co/{MEDSAM_META['repo']}/resolve/{MEDSAM_META['revision']}/"
        for name, expected in MEDSAM_META["files"].items():
            download_verified(store + name, folder / name, expected, f"MedSAM {name}")
        immutable_json(folder / "provenance.json", {k: v for k, v in MEDSAM_META.items() if k != "files"})
    return lic_sha


@contextmanager
def vendor_path(path: Path):
    s = str(path)
    added = s not in sys.path
    if added:
        sys.path.insert(0, s)
    try:
        yield
    finally:
        if added and s in sys.path:
            sys.path.remove(s)


def _eomt_block_step(block, x, attn_fn, attn_mask, rope):
    attn = block.attn if hasattr(block, "attn") else block.attention
    attn_out = attn_fn(attn, block.norm1(x), attn_mask, rope=rope)
    if hasattr(block, "ls1"):
        x = x + block.ls1(attn_out)
    elif hasattr(block, "layer_scale1"):
        x = x + block.layer_scale1(attn_out)
    mlp_out = block.mlp(block.norm2(x))
    if hasattr(block, "ls2"):
        x = x + block.ls2(mlp_out)
    elif hasattr(block, "layer_scale2"):
        x = x + block.layer_scale2(mlp_out)
    return x


class EoMTAdapter(nn.Module):
    """Wraps official tue-mps/eomt with gradient checkpointing and ImageNet un-normalization."""

    def __init__(self, eomt_net: nn.Module, criterion: nn.Module, img_size: int = 518, use_ckpt: bool = True):
        super().__init__()
        self.net = eomt_net
        self.criterion = criterion
        self.img_size = img_size
        self.use_ckpt = use_ckpt

    def _forward_eomt(self, x01: torch.Tensor):
        net = self.net
        x = (x01 - net.encoder.pixel_mean) / net.encoder.pixel_std
        rope = net.encoder.backbone.rope_embeddings(x) if hasattr(net.encoder.backbone, "rope_embeddings") else None
        x = net.encoder.backbone.patch_embed(x)
        if hasattr(net.encoder.backbone, "_pos_embed"):
            x = net.encoder.backbone._pos_embed(x)

        attn_mask = None
        mask_logits_per_layer, class_logits_per_layer = [], []
        n_blocks = len(net.encoder.backbone.blocks)
        insert_idx = n_blocks - net.num_blocks
        for i, block in enumerate(net.encoder.backbone.blocks):
            if i == insert_idx:
                q_tok = net.q.weight[None, :, :].expand(x.shape[0], -1, -1)
                x = torch.cat((q_tok, x), dim=1)
            if net.masked_attn_enabled and i >= insert_idx:
                mask_logits, class_logits = net._predict(net.encoder.backbone.norm(x))
                mask_logits_per_layer.append(mask_logits)
                class_logits_per_layer.append(class_logits)
                attn_mask = net._attn_mask(x, mask_logits, i)
            if self.training and self.use_ckpt:
                def _step(inp, _b=block, _m=attn_mask, _r=rope):
                    return _eomt_block_step(_b, inp, net._attn, _m, _r)
                x = grad_checkpoint(_step, x, use_reentrant=False)
            else:
                x = _eomt_block_step(block, x, net._attn, attn_mask, rope)

        mask_logits, class_logits = net._predict(net.encoder.backbone.norm(x))
        mask_logits_per_layer.append(mask_logits)
        class_logits_per_layer.append(class_logits)
        return mask_logits_per_layer, class_logits_per_layer

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        x01 = undo_imagenet_norm(pixel_values)
        if x01.shape[-2:] != (self.img_size, self.img_size):
            x01 = F.interpolate(x01, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        mask_list, class_list = self._forward_eomt(x01)
        logits = mask2former_logits(class_list[-1], mask_list[-1])
        objective = None
        if target is not None:
            t_in = target
            if t_in.shape[-2:] != (self.img_size, self.img_size):
                t_in = F.interpolate(t_in[:, None].float(), size=(self.img_size, self.img_size),
                                     mode="nearest")[:, 0]
            masks, classes = query_targets(t_in)
            targets = [{"masks": m, "labels": c} for m, c in zip(masks, classes)]
            total = None
            for ml, cl in zip(mask_list, class_list):
                losses = self.criterion(ml.float(), targets, cl.float())
                for k, v in losses.items():
                    if "mask" in k:
                        w = v * self.criterion.mask_coefficient
                    elif "dice" in k:
                        w = v * self.criterion.dice_coefficient
                    elif "cross_entropy" in k:
                        w = v * self.criterion.class_coefficient
                    else:
                        raise ValueError(f"Unknown EoMT loss key: {k}")
                    total = w if total is None else total + w
            objective = total / max(1, len(mask_list))
        return SimpleNamespace(logits=logits, objective=objective)


class SAM2UNeXTAdapter(nn.Module):
    """Wraps official WZH0120/SAM2-UNeXT with pretrained frozen DINOv2-L encoder."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        out = self.net(pixel_values)
        if out.shape[-2:] != pixel_values.shape[-2:]:
            out = F.interpolate(out, size=pixel_values.shape[-2:], mode="bilinear", align_corners=False)
        objective = None
        if target is not None:
            mask = target[:, None].float()
            objective = sam2_structure_loss(out, mask)
        return SimpleNamespace(logits=out.float(), objective=objective)


class FocalTransNetAdapter(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        raw = self.net(pixel_values)
        raw = (raw[0] if isinstance(raw, (list, tuple)) else raw).float()
        if target is not None and raw.shape[-2:] != target.shape[-2:]:
            raw = F.interpolate(raw, size=target.shape[-2:], mode="bilinear", align_corners=False)
        logits = raw[:, 1:2] - raw[:, 0:1]
        loss = isic_loss(raw, target) if target is not None else None
        return SimpleNamespace(logits=logits, objective=loss)


class MKUNetAdapter(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        raw = self.net(pixel_values)
        raw = (raw[0] if isinstance(raw, (list, tuple)) else raw).float()
        loss = sam2_structure_loss(raw, target[:, None].float()) if target is not None else None
        return SimpleNamespace(logits=raw, objective=loss)


class UGAUNetAdapter(nn.Module):
    def __init__(self, net: nn.Module, seg_loss: nn.Module, anchor_fn):
        super().__init__()
        self.net = net
        self.segment = seg_loss
        self.anchor = anchor_fn
        self.alpha = 0.0
        self.uncertainty = None

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        raw, features = self.net(pixel_values)
        loss = None
        if target is not None:
            truth = target.long()
            loss = self.segment(raw.float(), truth)
            if self.alpha > 0.0:
                require(self.uncertainty is not None, "Missing Train uncertainty map")
                with torch.autocast("cuda", enabled=False):
                    loss = loss + self.alpha * self.anchor(
                        feat=features.float(), gt=truth, u_fg=self.uncertainty, w_fg=None, **ANCHOR_CFG
                    )
        return SimpleNamespace(logits=raw.float()[:, 1:2] - raw.float()[:, 0:1], objective=loss)


class HyperbolicUNetAdapter(nn.Module):
    def __init__(self, net: nn.Module, criterion: nn.ModuleList):
        super().__init__()
        self.net = net
        self.criterion = criterion

    def forward(self, pixel_values: torch.Tensor, target: torch.Tensor | None = None):
        with torch.autocast("cuda", enabled=False):
            raw = self.net(pixel_values.float()).float()
        if target is not None and raw.shape[-2:] != target.shape[-2:]:
            raw = F.interpolate(raw, size=target.shape[-2:], mode="bilinear", align_corners=False)
        logits = raw[:, 1:2] - raw[:, 0:1]
        loss = sum(fn(raw, target.long()) for fn in self.criterion) if target is not None else None
        return SimpleNamespace(logits=logits, objective=loss)


def build_model(cfg: dict) -> nn.Module:
    code = cfg["id"]
    vdir = VENDOR_ROOT / cfg["vendor"]
    if code == "F01_EoMT":
        with vendor_path(vdir):
            vit_mod = importlib.import_module("models.vit")
            eomt_mod = importlib.import_module("models.eomt")
            loss_mod = importlib.import_module("training.mask_classification_loss")
            vit = vit_mod.ViT(img_size=(518, 518), patch_size=14, backbone_name="vit_large_patch14_reg4_dinov2")
            net = eomt_mod.EoMT(encoder=vit, num_classes=2, num_q=100, num_blocks=4, masked_attn_enabled=True)
            criterion = loss_mod.MaskClassificationLoss(
                num_points=12544, oversample_ratio=3.0, importance_sample_ratio=0.75,
                mask_coefficient=5.0, dice_coefficient=5.0, class_coefficient=2.0,
                num_labels=2, no_object_coefficient=0.1,
            )
            return EoMTAdapter(net, criterion, img_size=518, use_ckpt=True)

    if code == "F02_SAM2_UNeXT":
        import timm
        sam2_ckpt = WEIGHTS_ROOT / "sam2_hiera_large.pt"
        with vendor_path(vdir):
            mod = importlib.import_module("SAM2UNeXT")
            net = mod.SAM2UNeXT(checkpoint_path=str(sam2_ckpt))
        # Upstream SAM2UNeXT.py omits pretrained=True in the else branch when dinov2_path is None.
        net.dino = timm.create_model(
            "vit_large_patch14_dinov2", features_only=True, img_size=(448, 448), pretrained=True
        )
        for p in net.dino.parameters():
            p.requires_grad = False
        return SAM2UNeXTAdapter(net)

    if code == "F03_FocalTransNet":
        with vendor_path(vdir):
            core = importlib.import_module("networks.Net")
            return FocalTransNetAdapter(core.Net(img_size=512, dim_in=3, dim_out=2, split_size=[1, 2, 2, 16]))

    if code == "F04_MK_UNet":
        with vendor_path(vdir):
            core = importlib.import_module("mkunet_network")
            return MKUNetAdapter(core.MK_UNet())

    if code == "F05_UGA_UNet":
        with vendor_path(vdir):
            uga_mod = importlib.import_module("ugaunet.models.ugaunet")
            loss_mod = importlib.import_module("ugaunet.losses")
            net = uga_mod.UGAUNet(mode="fusion", in_channels=3, n_classes=2, base_ch=32, num_bottleneck_blocks=2)
            return UGAUNetAdapter(net, loss_mod.LossCEDice(w_ce=1.0, w_dice=1.0), loss_mod.anchor_loss_from_maps)

    if code == "F06_Hyperbolic_UNet":
        with vendor_path(vdir):
            core = importlib.import_module("unet.hyperbolic_unet.model")
            losses = importlib.import_module("losses")
            net = core.HUNet(n_channels=3, n_classes=2, curvature=0.1, trainable=True,
                             init_feats=8, depth=4, bilinear=False)
            crit = nn.ModuleList([
                losses.DiceLoss("multiclass", from_logits=True),
                losses.FocalLoss("multiclass", alpha=0.3, gamma=1.33),
            ])
            adapter = HyperbolicUNetAdapter(net, crit)
            adapter.register_state_dict_post_hook(plain_state_hook)
            return adapter

    raise ValueError(f"Unsupported model: {code}")


def build_optimizer_and_scheduler(model: nn.Module, cfg: dict):
    base_lr = cfg["lr"]
    wd = cfg["weight_decay"]
    if cfg["id"] == "F01_EoMT":
        # Layer-wise LR decay (LLRD=0.8) matching official EoMT paper.
        blocks = model.net.encoder.backbone.blocks
        n_blocks = len(blocks)
        llrd = cfg["llrd"]
        groups: dict[float, list] = {}
        block_ids = {}
        for idx, blk in enumerate(blocks):
            scale = llrd ** (n_blocks - idx)
            for p in blk.parameters():
                if p.requires_grad:
                    block_ids[id(p)] = base_lr * scale
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in block_ids:
                lr = block_ids[id(p)]
            elif "encoder.backbone.patch_embed" in name or "encoder.backbone.pos_embed" in name:
                lr = base_lr * (llrd ** (n_blocks + 1))
            else:
                lr = base_lr
            groups.setdefault(lr, []).append(p)
        param_groups = [{"params": ps, "lr": lr} for lr, ps in sorted(groups.items())]
        opt = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
    elif cfg["optimizer"] == "RiemannianAdam":
        from hypll.optim import RiemannianAdam
        opt = RiemannianAdam(model.parameters(), lr=base_lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=wd)

    def lr_factor(ep: int) -> float:
        warm = cfg["warmup"]
        if ep < warm:
            return (ep + 1) / max(1, warm)
        span = max(1, cfg["epochs"] - 1 - warm)
        phase = min(1.0, (ep - warm) / span)
        floor = cfg["min_lr"] / base_lr
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * phase))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["amp"] == "float16"))
    return opt, sched, scaler


def train_one_epoch(model, opt, scaler, batches, cfg, epoch: int, uga_mode: bool = False):
    model.train()
    opt.zero_grad(set_to_none=True)
    if uga_mode:
        warmup = int(cfg["anchor_warmup_fraction"] * cfg["epochs"])
        model.alpha = cfg["alpha_max"] * max(0, (epoch - 1) - warmup) / max(1, cfg["epochs"] - warmup)

    use_amp = cfg["amp"] == "float16"
    accum = cfg["accumulation"]
    total_loss = 0.0
    seen = 0
    updates = 0
    n_steps = len(batches)
    t0 = time.perf_counter()

    for step, batch in enumerate(batches, 1):
        if uga_mode:
            x, y, u, _ = batch
            model.uncertainty = torch.stack(u).cuda(non_blocking=True)
        else:
            x, y, _, _ = batch
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(pixel_values=x, target=y)
            obj = out.objective
        require(obj is not None and torch.isfinite(obj), f"Nonfinite loss at epoch {epoch} step {step}")
        scaler.scale(obj / accum).backward()
        total_loss += float(obj.detach().item()) * len(x)
        seen += len(x)

        if step % accum == 0 or step == n_steps:
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                [raw_tensor(p) for p in model.parameters() if raw_tensor(p).requires_grad],
                cfg["clip_grad_norm"],
                error_if_nonfinite=False,
            )
            finite = bool(torch.isfinite(norm))
            if not finite and not use_amp:
                raise FloatingPointError(f"Nonfinite FP32 grad at epoch {epoch} step {step}")
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            updates += int(finite)
            if finite and (updates == 1 or step % 400 == 0 or step == n_steps):
                print(
                    f"[{cfg['id']}] ep {epoch:02d}/{cfg['epochs']} step {step:04d}/{n_steps} "
                    f"loss={total_loss / max(1, seen):.4f} t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    require(updates > 0, f"No finite optimizer updates in epoch {epoch}")
    return total_loss / max(1, seen), updates


@torch.inference_mode()
def evaluate_split(model, batches, cfg, boundaries: bool = False):
    model.eval()
    use_amp = cfg["amp"] == "float16"
    total = torch.zeros(3, device="cuda")
    records = []
    eval_sz = (cfg["eval_size"], cfg["eval_size"])
    for x, y, native, keys in batches:
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        if y.shape[-2:] != eval_sz:
            y_eval = F.interpolate(y[:, None].float(), size=eval_sz, mode="nearest")[:, 0]
        else:
            y_eval = y
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(pixel_values=x).logits
        parts = loss_parts(resized(logits, eval_sz), y_eval)
        require(torch.isfinite(parts[0]).all(), "Nonfinite canonical evaluation loss")
        total += torch.stack([p.sum() for p in parts])
        for i, (truth, key) in enumerate(zip(native, keys)):
            prob = resized(logits[i:i + 1], truth.shape)[0].sigmoid()
            pred = (prob >= cfg["threshold"]).cpu().numpy()
            records.append({"key": key, **counts(pred, truth, boundaries)})
    agg = aggregate([{k: v for k, v in r.items() if k != "key"} for r in records])
    agg.update(dict(zip(("loss", "bce", "dice_loss"), (total / len(records)).tolist())))
    return agg, records


def write_csv(path: Path, rows_list: list[dict]) -> None:
    if not rows_list:
        return
    fieldnames = list(rows_list[0].keys())
    def _write(tmp: Path):
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_list)
    G4.atomic(path, _write)


def save_ckpt(path: Path, payload: dict) -> None:
    G4.atomic(path, lambda tmp: torch.save(payload, tmp))


def cuda_smoke(cfg: dict, dev: list[dict], archive: Path, uga_cache: Path | None) -> dict:
    G4.seed_all(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg).cuda()
    opt, sched, scaler = build_optimizer_and_scheduler(model, cfg)
    train_rows = [r for r in dev if r["split"] == "train"][: max(8, cfg["batch"] * cfg["accumulation"])]
    val_rows = [r for r in dev if r["split"] == "val"][: max(2, cfg["batch"])]
    if cfg["id"] == "F05_UGA_UNet":
        require(uga_cache is not None, "Missing UGA cache")
        tr_ds = uga.AnchorTrain(archive, train_rows, cfg["size"], uga_cache)
    else:
        tr_ds = PlantDataset(archive, train_rows, cfg["size"], True)
    va_ds = PlantDataset(archive, val_rows, cfg["size"], False)
    try:
        tr_loader = loader(tr_ds, cfg["batch"], cfg["seed"] + 1)
        va_loader = loader(va_ds, cfg["batch"], cfg["seed"])
        loss, updates = train_one_epoch(model, opt, scaler, tr_loader, cfg, epoch=1, uga_mode=(cfg["id"] == "F05_UGA_UNet"))
        metrics, _ = evaluate_split(model, va_loader, cfg, boundaries=True)
        peak_mib = torch.cuda.max_memory_allocated() / (2 ** 20)
        info = {
            "state": "PASS",
            **count_params(model),
            "updates": updates,
            "smoke_loss": float(loss),
            "smoke_val_dice": float(metrics["macro"]["dice"]),
            "peak_mib": float(peak_mib),
        }
        del model, opt, sched, scaler
        gc.collect()
        torch.cuda.empty_cache()
        return info
    finally:
        tr_ds.close()
        va_ds.close()


def _collate_uga(items):
    xs, ys, us, keys = zip(*items)
    return torch.stack(xs), torch.stack(ys), us, keys


def _uga_loader(ds, batch: int, seed: int):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=True, collate_fn=_collate_uga,
        generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0,
    )


def build_validation_csv(records: list[dict], profiles: dict) -> list[dict]:
    from .g4_metrics import scores
    out = []
    for r in records:
        base = {k: v for k, v in r.items() if k != "key"}
        sc = scores(base)
        tn, fp, fn = r["tn"], r["fp"], r["fn"]
        sc["background_iou"] = tn / (tn + fp + fn) if (tn + fp + fn) else 1.0
        out.append({**r, **profiles[r["key"]], **sc})
    return out


def run(code: str, role: str) -> None:
    cfg = config_for(code)
    lock, dev, _, monitor_ids, profiles = team.checked_inputs(check_assets=True)
    require(torch.cuda.is_available(), "CUDA required for Fair-SOTA training")
    for row in dev:
        member_guard(row)

    job_root = ROOT / "runs/team_platform/comparators" / code
    out_dir = job_root / code
    out_dir.mkdir(parents=True, exist_ok=True)
    uga_cache = job_root / "uncertainty" if code == "F05_UGA_UNet" else None

    team.initialize_runtime()
    with G4.process_lock(job_root / "worker.lock"), team.g9.baseline.gpu_locks():
        try:
            if (out_dir / "handoff.json").is_file():
                target = packages.pack(out_dir, ROOT / "runs/team_platform/upload" / role)
                print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
                return

            G4.heartbeat(job_root, "RUNNING", "fetch_assets", model=code, test_locked=True)
            lic_sha = fetch_assets(code)

            if code == "F05_UGA_UNet":
                train_rows_all = [r for r in dev if r["split"] == "train"]
                def _prog(i, n):
                    if i == 1 or i % 200 == 0 or i == n:
                        print(f"[F05_UGA_UNet] MedSAM uncertainty {i}/{n}", flush=True)
                uga.build(train_rows_all, team.RAW, VENDOR_ROOT / "MedSAM", VENDOR_ROOT / "UGA-UNet", uga_cache, _prog)

            G4.save_json(out_dir / "config.json", cfg)
            hw = {
                **team.environment(),
                "gpu": torch.cuda.get_device_name(0),
                "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
                "precision": cfg["amp"],
                "assigned_role": role,
                "license_sha256": lic_sha,
                "test_locked": True,
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            }
            G4.save_json(job_root / "hardware_and_environment.json", hw)

            smoke_info = cuda_smoke(cfg, dev, team.RAW, uga_cache)
            print(f"[{code}] SMOKE PASS | params={smoke_info['parameters']:,} trainable={smoke_info['trainable']:,} "
                  f"peak={smoke_info['peak_mib']:.0f} MiB", flush=True)

            ident = {
                "config": cfg,
                "benchmark": G4.EXPECTED_SHA,
                "split": G4.EXPECTED_SHA,
                "monitor": G4.digest(team.INPUTS / "train_monitor_ids.csv"),
                "license_sha256": lic_sha,
                "study": FAIR_STUDY,
            }

            train_rows = [r for r in dev if r["split"] == "train"]
            val_rows = [r for r in dev if r["split"] == "val"]
            monitor_rows = [r for r in dev if r["key"] in monitor_ids]
            require(len(train_rows) == 4442 and len(val_rows) == 749 and len(monitor_rows) == 512,
                    "Unexpected PlantSeg split counts")

            G4.seed_all(cfg["seed"])
            model = build_model(cfg).cuda()
            opt, sched, scaler = build_optimizer_and_scheduler(model, cfg)
            pcounts = count_params(model)

            last_path = out_dir / "last.pt"
            best_un_path = out_dir / "best_val_dice.pt"
            best_el_path = out_dir / "best_gap_constrained.pt"

            start_epoch = 1
            history: list[dict] = []
            best_un_ep = 0
            best_un_dice = -1.0
            best_el_ep = 0
            best_el_dice = -1.0
            stale = 0
            peak_mib = smoke_info["peak_mib"]
            stop_reason = "max_epochs"

            if last_path.is_file():
                saved = torch.load(last_path, map_location="cpu", weights_only=True)
                require(saved["identity"] == ident, "Resume identity mismatch")
                model.load_state_dict(saved["model"], strict=True)
                opt.load_state_dict(saved["optimizer"])
                sched.load_state_dict(saved["scheduler"])
                scaler.load_state_dict(saved["scaler"])
                history = saved["history"]
                start_epoch = len(history) + 1
                best_un_ep = saved["best_un_ep"]
                best_un_dice = saved["best_un_dice"]
                best_el_ep = saved["best_el_ep"]
                best_el_dice = saved["best_el_dice"]
                stale = saved["stale"]
                peak_mib = max(peak_mib, saved.get("peak_mib", 0.0))
                print(f"[{code}] Resuming from epoch {start_epoch}", flush=True)

            uga_mode = code == "F05_UGA_UNet"
            tr_ds = (uga.AnchorTrain(team.RAW, train_rows, cfg["size"], uga_cache)
                     if uga_mode else PlantDataset(team.RAW, train_rows, cfg["size"], True))
            mon_ds = PlantDataset(team.RAW, monitor_rows, cfg["size"], False)
            val_ds = PlantDataset(team.RAW, val_rows, cfg["size"], False)

            try:
                for ep in range(start_epoch, cfg["epochs"] + 1):
                    G4.heartbeat(job_root, "RUNNING", "training", model=code, epoch=ep, test_locked=True)
                    torch.cuda.reset_peak_memory_stats()
                    G4.seed_all(cfg["seed"] + ep)
                    t0 = time.perf_counter()
                    tr_loader = (_uga_loader(tr_ds, cfg["batch"], cfg["seed"] + ep)
                                 if uga_mode else loader(tr_ds, cfg["batch"], cfg["seed"] + ep))
                    tr_loss, updates = train_one_epoch(model, opt, scaler, tr_loader, cfg, ep, uga_mode=uga_mode)
                    t_train = time.perf_counter() - t0

                    t1 = time.perf_counter()
                    mon_metrics, _ = evaluate_split(model, loader(mon_ds, cfg["batch"], cfg["seed"]), cfg, boundaries=False)
                    val_metrics, _ = evaluate_split(model, loader(val_ds, cfg["batch"], cfg["seed"]), cfg, boundaries=True)
                    t_eval = time.perf_counter() - t1
                    peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / (2 ** 20))

                    lr_now = opt.param_groups[-1]["lr"]
                    sched.step()

                    loss_gap = abs(val_metrics["loss"] - mon_metrics["loss"])
                    f1_gap = abs(mon_metrics["macro"]["dice"] - val_metrics["macro"]["dice"])
                    both_pass = (loss_gap < 0.10) and (f1_gap < 0.10)
                    val_dice = val_metrics["macro"]["dice"]

                    improved = val_dice > (best_un_dice + cfg["min_delta"])
                    if val_dice > best_un_dice:
                        best_un_dice = val_dice
                        best_un_ep = ep
                        save_ckpt(best_un_path, {"model": model.state_dict(), "epoch": ep, "identity": ident})
                    if both_pass and val_dice > best_el_dice:
                        best_el_dice = val_dice
                        best_el_ep = ep
                        save_ckpt(best_el_path, {"model": model.state_dict(), "epoch": ep, "identity": ident})

                    stale = 0 if improved else stale + 1
                    row = {
                        "epoch": ep,
                        "optimization_loss": round(tr_loss, 6),
                        "train_monitor_loss": round(mon_metrics["loss"], 6),
                        "validation_loss": round(val_metrics["loss"], 6),
                        "train_monitor_f1": round(mon_metrics["macro"]["dice"], 6),
                        "validation_f1": round(val_dice, 6),
                        "train_monitor_iou": round(mon_metrics["macro"]["iou"], 6),
                        "validation_iou": round(val_metrics["macro"]["iou"], 6),
                        "validation_bf1_2px": round(val_metrics["macro"]["bf1_2px"], 6),
                        "loss_gap": round(loss_gap, 6),
                        "f1_gap": round(f1_gap, 6),
                        "loss_gap_pass": loss_gap < 0.10,
                        "f1_gap_pass": f1_gap < 0.10,
                        "both_gap_pass": both_pass,
                        "lr": lr_now,
                        "duration_s": round(t_train + t_eval, 2),
                        "optimizer_updates": updates,
                        "stale": stale,
                        "best_unconstrained_epoch": best_un_ep,
                        "best_eligible_epoch": best_el_ep,
                    }
                    history.append(row)
                    write_csv(out_dir / "history.csv", history)
                    save_ckpt(last_path, {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                        "identity": ident,
                        "epoch": ep,
                        "history": history,
                        "best_un_ep": best_un_ep,
                        "best_un_dice": best_un_dice,
                        "best_el_ep": best_el_ep,
                        "best_el_dice": best_el_dice,
                        "stale": stale,
                        "peak_mib": peak_mib,
                    })
                    tag = "ELIGIBLE" if both_pass else "GAP>0.1"
                    print(
                        f"[{code}] EP {ep:02d}/{cfg['epochs']} | ValDice={val_dice*100:.2f}% "
                        f"IoU={val_metrics['macro']['iou']*100:.2f}% BF1={val_metrics['macro']['bf1_2px']*100:.2f}% | "
                        f"LossGap={loss_gap:.4f} DiceGap={f1_gap:.4f} [{tag}] | stale={stale} | {t_train+t_eval:.0f}s",
                        flush=True,
                    )
                    if ep >= cfg["min_epochs"] and stale >= cfg["patience"]:
                        stop_reason = "early_stopping"
                        break

                # Final native-resolution validation exports for both policies
                checkpoints = {}
                for policy, ckpt_path, target_ep in [
                    ("unrestricted", best_un_path, best_un_ep),
                    ("eligible", best_el_path, best_el_ep),
                ]:
                    if target_ep <= 0 or not ckpt_path.is_file():
                        continue
                    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(blob["model"], strict=True)
                    metrics, records = evaluate_split(model, loader(val_ds, cfg["batch"], cfg["seed"]), cfg, boundaries=True)
                    val_csv_rows = build_validation_csv(records, profiles)
                    write_csv(out_dir / f"{policy}_validation.csv", val_csv_rows)
                    checkpoints[policy] = {
                        "file": ckpt_path.name,
                        "sha256": G4.digest(ckpt_path),
                        "epoch": target_ep,
                        "metrics": metrics,
                        "history": history[target_ep - 1],
                    }

                summary = {
                    "identity": ident,
                    "checkpoints": checkpoints,
                    "epochs": len(history),
                    "stop_reason": stop_reason,
                    "parameters": pcounts["parameters"],
                    "trainable": pcounts["trainable"],
                    "elapsed_training_s": sum(r["duration_s"] for r in history),
                    "peak_mib": peak_mib,
                    "smoke": smoke_info,
                    "selection_status": "ELIGIBLE" if "eligible" in checkpoints else "UNRESTRICTED_ONLY",
                    "test_locked": True,
                }
                G4.save_json(out_dir / "checkpoint_comparison.json", summary)
                G4.save_json(out_dir / "hardware_and_environment.json", hw)

                artifact_names = [
                    "config.json", "history.csv", "checkpoint_comparison.json",
                    "best_val_dice.pt", "unrestricted_validation.csv",
                ]
                if "eligible" in checkpoints:
                    artifact_names += ["best_gap_constrained.pt", "eligible_validation.csv"]
                handoff = {
                    "model": code,
                    "study": FAIR_STUDY,
                    "test_locked": True,
                    "files": {n: G4.digest(out_dir / n) for n in artifact_names},
                }
                G4.save_json(out_dir / "handoff.json", handoff)

                target = packages.pack(out_dir, ROOT / "runs/team_platform/upload" / role)
                print("READY_TO_UPLOAD", target, target.with_suffix(".zip.sha256"), flush=True)
                G4.heartbeat(job_root, "COMPLETED", "verified_validation", model=code, test_locked=True)
            finally:
                tr_ds.close()
                mon_ds.close()
                val_ds.close()
        except Exception as exc:
            G4.heartbeat(job_root, "BLOCKED", "fair_sota_error", model=code, reason=str(exc), test_locked=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("code", choices=sorted(FAIR_CONFIGS))
    parser.add_argument("--role", choices=("P", "F"))
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if args.fetch_only:
        fetch_assets(args.code)
    elif args.role is None:
        parser.error("--role is required for training")
    else:
        run(args.code, args.role)
