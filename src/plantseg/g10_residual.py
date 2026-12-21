"""Residual feature fusion attached before the published SAM2-UNet head."""
import torch
from torch import nn
from torch.nn import functional as F

PAIRS = ((0, 1), (0, 2), (1, 2))
MODES = {"G10-M": "mean", "G10-W": "weighted", "G10-T": "static", "G10-F": "choquet"}


def effective_capacity(weights, additive=False):
    a, b, c = weights.split(3, dim=1)
    upper = (b + c) * .5 if additive else c
    singleton = a + torch.stack((upper[:, 0] + upper[:, 1], upper[:, 0] + upper[:, 2],
                                upper[:, 1] + upper[:, 2]), dim=1)
    return singleton, torch.zeros_like(b) if additive else b - c


def combine(features, weights, additive=False):
    singleton, interactions = effective_capacity(weights, additive)
    fused = sum(singleton[:, i:i+1] * x for i, x in enumerate(features))
    if not additive:
        fused = fused + sum(interactions[:, k:k+1] * torch.minimum(features[i], features[j])
                            for k, (i, j) in enumerate(PAIRS))
    return fused


def resized(x, target):
    return F.interpolate(x, size=target, mode="bilinear", align_corners=False)


class ResidualFusion(nn.Module):
    def __init__(self, mode, width=32, grid=128, hidden=16):
        super().__init__()
        if mode not in MODES.values():
            raise ValueError(f"Unknown feature fusion: {mode}")
        self.mode, self.grid = mode, (grid, grid)
        self.projections = nn.ModuleList(nn.Sequential(nn.Conv2d(64, width, 1), nn.GroupNorm(1, width))
                                         for _ in range(3))
        self.residual = nn.Conv2d(width, 64, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.static = nn.Parameter(torch.zeros(1, 9, 1, 1)) if mode == "static" else None
        self.gate = None
        if mode in {"weighted", "choquet"}:
            self.gate = nn.Sequential(nn.Conv2d(3 * width, hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(hidden, 9, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        self.observe = False
        self.stats = None

    def forward(self, decoder, sources):
        features = [resized(p(x), self.grid) for p, x in zip(self.projections, sources, strict=True)]
        weights = None
        if self.gate is not None:
            grid = tuple(side // 4 for side in self.grid)
            pooled = torch.cat([F.adaptive_avg_pool2d(x, grid) for x in features], dim=1)
            weights = resized(self.gate(pooled).float(), self.grid).softmax(1)
        elif self.static is not None:
            weights = self.static.float().softmax(1)
        fused = sum(features) / 3 if weights is None else combine(
            [x.float() for x in features], weights, self.mode == "weighted")
        if fused.shape[-2:] != decoder.shape[-2:]:
            fused = resized(fused, decoder.shape[-2:])
        residual = self.residual(fused)
        if self.observe:
            self.record(sources, features, decoder, residual, weights)
        return decoder + residual

    @torch.no_grad()
    def record(self, sources, features, decoder, residual, weights):
        def rms(tensor):
            return tensor.float().square().flatten(1).mean(1).sqrt()

        info = {}
        for label, raw, projected in zip(("L", "R", "G"), sources, features, strict=True):
            for prefix, x in (("source", raw), ("projected", projected)):
                info[f"{prefix}_{label}_mean"] = x.float().flatten(1).mean(1)
                info[f"{prefix}_{label}_rms"] = rms(x)
        info["decoder_rms"] = rms(decoder)
        info["residual_rms"] = rms(residual)
        info["residual_over_decoder"] = info["residual_rms"] / info["decoder_rms"].clamp_min(1e-12)
        if weights is not None:
            w = weights.expand(len(decoder), -1, -1, -1)
            singleton, interaction = effective_capacity(w, self.mode == "weighted")
            entropy = -(w * w.clamp_min(1e-30).log()).sum(1)
            info["gate_entropy"] = entropy.flatten(1).mean(1) / 2.1972245773362196
            info["dominant_weight_fraction"] = (w.max(1).values > .9).float().flatten(1).mean(1)
            for values, labels, prefix in ((singleton, ("L", "R", "G"), "singleton"),
                                            (interaction, ("LR", "LG", "RG"), "pair")):
                for i, label in enumerate(labels):
                    vec = values[:, i].flatten(1)
                    info[f"{prefix}_{label}_mean"] = vec.mean(1)
                    info[f"{prefix}_{label}_abs_mean"] = vec.abs().mean(1)
                    info[f"{prefix}_{label}_spatial_std"] = vec.std(1, correction=0)
        self.stats = [dict(zip(info, values, strict=True)) for values in
                      torch.stack(list(info.values()), dim=1).cpu().tolist()]


class ResidualSAM2UNet(nn.Module):
    def __init__(self, original, fusion):
        super().__init__()
        self.original, self.fusion = original, fusion
        self.shapes = None

    def forward(self, x):
        # Keep the vendored forward through up3 and both auxiliary heads unchanged.
        net = self.original
        x1, x2, x3, x4 = net.encoder(x)
        x1, x2, x3, x4 = net.rfb1(x1), net.rfb2(x2), net.rfb3(x3), net.rfb4(x4)
        x = net.up1(x4, x3)
        out1 = F.interpolate(net.side1(x), scale_factor=16, mode="bilinear")
        x = net.up2(x, x2)
        out2 = F.interpolate(net.side2(x), scale_factor=8, mode="bilinear")
        d = net.up3(x, x1)
        sources = (x1, x2, x4)
        self.shapes = {"sources": [list(t.shape) for t in sources], "decoder": list(d.shape)}
        out = F.interpolate(net.head(self.fusion(d, sources)), scale_factor=4, mode="bilinear")
        return out, out1, out2


class NativeEMA(nn.Module):
    """Store EMA tensors only for changing parameters and buffers."""
    def __init__(self, student):
        super().__init__()
        self.student = student
        self.names = []
        entries = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
        entries.extend(student.named_buffers())
        self.parameter_count = sum(p.requires_grad for p in student.parameters())
        for i, (name, tensor) in enumerate(entries):
            self.names.append(name)
            self.register_buffer(f"avg_{i}", tensor.detach().clone())

    def shadow(self):
        return {name: getattr(self, f"avg_{i}") for i, name in enumerate(self.names)}

    @torch.no_grad()
    def update(self, decay):
        current = dict(self.student.named_parameters()) | dict(self.student.named_buffers())
        for i, (name, avg) in enumerate(self.shadow().items()):
            if i < self.parameter_count:
                avg.lerp_(current[name], 1 - decay)
            else:
                avg.copy_(current[name])

    def forward(self, pixel_values, target=None):
        if target is not None:
            return self.student(pixel_values=pixel_values, target=target)
        if self.training:
            raise RuntimeError("EMA inference requires eval mode")
        return torch.func.functional_call(self.student, self.shadow(), (), {"pixel_values": pixel_values})
