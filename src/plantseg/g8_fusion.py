"""Single MiT-B2 encoder with matched three-branch fusion heads."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

MODES = {"F1": "mean", "F2": "adaptive_average", "F3": "static_choquet", "F4": "adaptive_choquet"}
PAIRS = ((0, 1), (0, 2), (1, 2))
WIDTH = 24


def terms(p, mode, complement=False):
    values = [p[:, i:i+1] for i in range(3)]
    pairs = [(values[i], values[j]) for i, j in PAIRS]
    if mode == "adaptive_average":
        averages = [(a+b)*.5 for a,b in pairs]
        return torch.cat(values+averages+averages, 1)
    lower, upper = (torch.maximum,torch.minimum) if complement else (torch.minimum,torch.maximum)
    return torch.cat(values+[lower(a,b) for a,b in pairs]+[upper(a,b) for a,b in pairs], 1)


def fuse(p, weights, mode, complement=False):
    if mode == "mean":
        return p.mean(1, keepdim=True)
    return (terms(p,mode,complement)*weights).sum(1, keepdim=True)


def fuse_logits(logits, weights, mode):
    p = fuse(logits.float().sigmoid(), weights, mode)
    q = fuse((-logits.float()).sigmoid(), weights, mode, complement=True)
    tiny = torch.finfo(torch.float32).tiny
    return p.clamp_min(tiny).log()-q.clamp_min(tiny).log()


class MultiScale(torch.nn.Module):
    def __init__(self, encoder, mode):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        self.projections = nn.ModuleList(nn.Sequential(nn.Conv2d(channels, WIDTH, 1), nn.GELU())
                                         for channels in (64,128,320,512))
        self.branches = nn.ModuleList(nn.Conv2d(WIDTH,1,1) for _ in range(3))
        self.static = nn.Parameter(torch.zeros(1,9,1,1)) if mode=="static_choquet" else None
        self.gate = None
        if mode.startswith("adaptive"):
            self.gate = nn.Sequential(nn.Conv2d(3*WIDTH,16,3,padding=1),nn.GELU(),nn.Conv2d(16,9,1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, pixel_values):
        stages = self.encoder(pixel_values, output_hidden_states=True, return_dict=True).hidden_states
        size = stages[0].shape[-2:]
        def project(i):
            value = self.projections[i](stages[i])
            return value if i==0 else F.interpolate(value,size,mode="bilinear",align_corners=False)
        local = project(0)
        regional = (project(1)+project(2))*.5
        global_ = project(3)
        features = (local,regional,global_)
        logits = torch.cat([head(value) for head,value in zip(self.branches,features,strict=True)],1)
        raw = self.gate(torch.cat(features,1)) if self.gate is not None else self.static
        with torch.autocast(logits.device.type,enabled=False):
            weights = raw.float().softmax(1) if raw is not None else None
            fused = fuse_logits(logits,weights,self.mode)
        return SimpleNamespace(logits=fused, branch_logits=logits, weights=weights, fusion_mode=self.mode)
