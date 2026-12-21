"""DECF and four capacity ablations sharing the frozen G11-F input convention."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import jrc_choquet as jrc
from .g4_metrics import loss_parts


def entropy(probability):
    p = probability.clamp(jrc.EPSILON, 1-jrc.EPSILON)
    return -p*p.log() - (1-p)*torch.log1p(-p)


def balanced(values, subset, target):
    """Average present class means per image, then average the batch."""
    selected = torch.stack((subset & (target == 0), subset & (target == 1)), dim=1)
    counts = selected.sum((-1, -2))
    means = (values[:, None]*selected).sum((-1, -2))/counts.clamp_min(1)
    classes = (counts > 0).sum(1)
    return (means.sum(1)/classes.clamp_min(1)).sum()/(classes > 0).sum().clamp_min(1)


def decf_losses(logits, baseline, target):
    y = target.float()
    hard = baseline >= .5
    correct = hard == y.bool()
    segmentation, bce, dice = loss_parts(logits, y)
    recovery = balanced(F.binary_cross_entropy_with_logits(logits, y, reduction="none"), ~correct, y)
    probability = logits.sigmoid()
    confidence_drop = torch.where(hard, baseline-probability, probability-baseline)
    preservation = balanced(confidence_drop.relu().square(), correct, y)
    return dict(segmentation=segmentation.mean(), bce=bce.mean(), dice=dice.mean(),
                recovery=recovery, preservation=preservation)


class DECF(nn.Module):
    """Correct E1 with disjoint residual routes on the canonical grid."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList((jrc.stage(12,32,4,4), jrc.stage(32,64,2,2), jrc.stage(64,96,2,2)))
        self.decode_mid = jrc.stage(160,64,1,1)
        self.decode_fine = jrc.stage(96,32,1,1)
        self.dcr = self.head()
        self.jer = self.head()

    @staticmethod
    def head():
        head = nn.Sequential(nn.Conv2d(32,32,3,padding=1,bias=False), nn.GroupNorm(8,32),
                             nn.SiLU(),nn.Conv2d(32,1,1))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def forward(self, pixel_values, target=None):
        rgb, z = pixel_values[:,:3], pixel_values[:,3:].float()
        p = z.sigmoid()
        baseline = p.mean(1)
        disagreement = (p[:,0] >= .5) != (p[:,1] >= .5)
        features = torch.cat((rgb.float(),p,z,entropy(p),baseline[:,None],
                              (p[:,0:1]-p[:,1:2]).abs(),disagreement[:,None]), dim=1)
        fine = self.encoder[0](features)
        mid = self.encoder[1](fine)
        deep = self.encoder[2](mid)
        x = self.decode_mid(torch.cat((upsample(deep,mid.shape[-2:]),mid), dim=1))
        x = self.decode_fine(torch.cat((upsample(x,fine.shape[-2:]),fine), dim=1))
        dcr = upsample(self.dcr(x).float(),p.shape[-2:])[:,0]
        jer = upsample(self.jer(x).float(),p.shape[-2:])[:,0]
        z0 = baseline.clamp(jrc.EPSILON,1-jrc.EPSILON).logit()
        logits = z0 + torch.where(disagreement,dcr,jer)
        parts = decf_losses(logits,baseline,target) if target is not None else None
        return SimpleNamespace(logits=logits[:,None],probability=logits.sigmoid(),parts=parts,
                               disagreement=disagreement,dcr=dcr,jer=jer,region_capacity=None,log_risk=None)


def upsample(x, shape):
    return F.interpolate(x,size=shape,mode="bilinear",align_corners=False)


def monomials(raw, variant):
    """Capacity values in legacy subset order, plus weights for the direct formula."""
    if variant in ("F6-A1","F6-A2"):
        return jrc.capacity(raw), None
    weights = raw.float().softmax(1)
    a,b,c = weights[:,:3].unbind(1)
    if variant == "F6-A3":
        d,e,f,g,h,i = weights[:,3:].unbind(1)
        a,b,c = a+g+h,b+g+i,c+h+i
        ab,ac,bc = d-g,e-h,f-i
    else:
        ab = ac = bc = 0.
    capacity = torch.stack((torch.zeros_like(a),a,b,a+b+ab,c,a+c+ac,b+c+bc,torch.ones_like(a)),1)
    return capacity,weights


def weighted_probability(p, capacity, weights, variant):
    if weights is None:
        return jrc.sorted_choquet(p,capacity)
    if variant == "F6-A4":
        return (weights*p).sum(1)
    low = [torch.minimum(p[:,i],p[:,j]) for i,j in jrc.PAIRS]
    high = [torch.maximum(p[:,i],p[:,j]) for i,j in jrc.PAIRS]
    return (weights*torch.cat((p,torch.stack(low+high,1)),1)).sum(1)


class JRCVariant(jrc.JRCChoquet):
    def __init__(self, variant):
        if variant == "F6-A2":
            nn.Module.__init__(self)
            self.raw = nn.Parameter(torch.tensor([-math.log(2)]*3+[0.]*3).reshape(1,6,1,1))
        else:
            super().__init__()
            if variant in ("F6-A3","F6-A4"):
                layer = nn.Conv2d(32,9 if variant == "F6-A3" else 3,1)
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
                self.capacity_head[-1] = layer
        self.variant = variant

    def forward(self, pixel_values, target=None):
        rgb, logits = pixel_values[:,:3], pixel_values[:,3:].float()
        p = logits.sigmoid()
        log_q = None
        if self.variant != "F6-A2":
            features, pyramid = jrc.risk_features(rgb,logits,p), []
            shape = tuple(size//jrc.TILE for size in p.shape[-2:])
            for stage in self.encoder:
                features = stage(features)
                pyramid.append(F.adaptive_avg_pool2d(features,shape))
            log_q = self.risk_head(torch.cat(pyramid,1)).float().log_softmax(1)
        supervised = self.variant in ("F6-A3","F6-A4")
        with torch.autocast(device_type=p.device.type,enabled=False):
            if log_q is None:
                raw = self.raw
            else:
                q = (log_q.detach() if supervised else log_q).exp()
                context = torch.einsum("bcij,cd->bdij",q,self.descriptors)
                raw = self.capacity_head(torch.cat((q,context),1))
            canonical_raw = upsample(raw,p.shape[-2:]) if log_q is not None else raw.expand(len(p),-1,*p.shape[-2:])
            capacity, weights = monomials(canonical_raw,self.variant)
            probability = weighted_probability(p,capacity,weights,self.variant)
            scores = probability.clamp(jrc.EPSILON,1-jrc.EPSILON).logit()
            parts = None
            if target is not None:
                y = target.float()
                bce = F.binary_cross_entropy_with_logits(scores,y)
                dice = (1-(2*(probability*y).sum((1,2))+1)/(probability.sum((1,2))+y.sum((1,2))+1)).mean()
                parts = dict(segmentation=bce+dice,bce=bce,dice=dice)
                if supervised:
                    empiric,valid = jrc.joint_target(p,y)
                    parts["risk"] = jrc.risk_loss(log_q,empiric,valid)
            region_capacity,_ = monomials(raw,self.variant)
        return SimpleNamespace(logits=scores[:,None],probability=probability,parts=parts,
                               region_capacity=region_capacity,log_risk=log_q if supervised else None)


def build(code):
    return DECF() if code == "C7" else JRCVariant(code)
