"""F6 joint regional risk and normalized three-expert Choquet fusion."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

PAIRS = ((0, 1), (0, 2), (1, 2))
CAPACITY_ORDER = ("empty", "A", "B", "AB", "C", "AC", "BC", "ABC")
EPSILON = 1e-7
TILE = 32


def capacity(raw):
    a = raw[:, :3].float().sigmoid()
    floors = torch.stack([torch.maximum(a[:, i], a[:, j]) for i, j in PAIRS], dim=1)
    ab, ac, bc = (floors + (1 - floors) * raw[:, 3:].float().sigmoid()).unbind(1)
    pa, pb, pc = a.unbind(1)
    return torch.stack((torch.zeros_like(pa), pa, pb, ab, pc, ac, bc, torch.ones_like(pa)), dim=1)


def mobius(mu):
    empty, a, b, ab, c, ac, bc, full = mu.unbind(1)
    return torch.stack((a-empty, b-empty, ab-a-b+empty, c-empty, ac-a-c+empty,
                        bc-b-c+empty, full-ab-ac-bc+a+b+c-empty), dim=1)


def indices(mu):
    ma, mb, mab, mc, mac, mbc, mabc = mobius(mu).unbind(1)
    shapley = torch.stack((ma+(mab+mac)/2+mabc/3, mb+(mab+mbc)/2+mabc/3,
                           mc+(mac+mbc)/2+mabc/3), dim=1)
    interaction = torch.stack((mab+mabc/2, mac+mabc/2, mbc+mabc/2, mabc), dim=1)
    return shapley, interaction


def sorted_choquet(probs, mu):
    values, order = probs.float().sort(dim=1)
    bits = 1 << order
    low, mid, high = values.unbind(1)
    pair = mu.gather(1, bits[:, 1:2] + bits[:, 2:3])[:, 0]
    top = mu.gather(1, bits[:, 2:3])[:, 0]
    return low + (mid-low)*pair + (high-mid)*top


def mobius_choquet(probs, mu):
    a,b,c = probs.unbind(1)
    ma,mb,mab,mc,mac,mbc,mabc = mobius(mu).unbind(1)
    return (ma*a + mb*b + mc*c + mab*torch.minimum(a,b) + mac*torch.minimum(a,c)
            + mbc*torch.minimum(b,c) + mabc*probs.amin(1))


def correctness_state(probs, y):
    match = (probs >= .5) == y[:, None].bool()
    return 4*match[:,0].long() + 2*match[:,1].long() + match[:,2].long()


def joint_target(probs, y, tile=TILE):
    """Empirical class-by-correctness histogram, excluding invalid/padded pixels."""
    valid = (y==0) | (y==1)
    category = 8*(y==1).long() + correctness_state(probs, y)
    h,w = y.shape[-2:]
    pad = (0, (-w)%tile, 0, (-h)%tile)
    if pad[1] or pad[3]:
        category = F.pad(category, pad)
        valid = F.pad(valid, pad)
    def tiles(x):
        return x.unfold(1, tile, tile).unfold(2, tile, tile).flatten(-2)
    valid = tiles(valid).float()
    hist = torch.zeros((*valid.shape[:-1], 16), device=y.device, dtype=torch.float32)
    hist.scatter_add_(-1, tiles(category), valid)
    counts = hist.sum(-1)
    return (hist/counts.unsqueeze(-1).clamp_min(1)).permute(0,3,1,2), counts > 0


def risk_loss(log_risk, target, valid):
    kl = (target * (target.clamp_min(1e-30).log() - log_risk)).sum(1)
    return (kl*valid).sum()/valid.sum().clamp_min(1)


def joint_descriptor_matrix():
    rows = []
    for label in (0, 1):
        for state in range(8):
            bits = [bool(state & bit) for bit in (4,2,1)]
            joint = [not bits[i] and not bits[j] for i,j in PAIRS]
            disagree = [bits[i] != bits[j] for i,j in PAIRS]
            class_errors = [cls == label and x for cls in (0,1) for x in (*joint, state==0)]
            rows.append([*bits, *joint, *disagree, state==0, state==7, label, *class_errors])
    return torch.tensor(rows, dtype=torch.float32)


def risk_features(rgb, logits, probs):
    p = probs.clamp(EPSILON, 1-EPSILON)
    entropy = -p*p.log() - (1-p)*torch.log1p(-p)
    differences = [torch.abs(probs[:,i:i+1]-probs[:,j:j+1]) for i,j in PAIRS]
    average = probs.mean(1, keepdim=True)
    span = probs.amax(1, keepdim=True)-probs.amin(1, keepdim=True)
    return torch.cat((rgb.float(), logits, probs, entropy, *differences, average, span), dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                                  nn.GroupNorm(8, channels), nn.SiLU(),
                                  nn.Conv2d(channels, channels, 1, bias=False), nn.GroupNorm(8, channels))

    def forward(self, x):
        return F.silu(x + self.path(x))


def stage(incoming, outgoing, size, stride):
    return nn.Sequential(nn.Conv2d(incoming, outgoing, size, stride=stride, bias=False),
                         nn.GroupNorm(8, outgoing), nn.SiLU(), ResidualBlock(outgoing))


class JRCChoquet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList((stage(17,32,4,4), stage(32,64,2,2), stage(64,96,2,2)))
        self.risk_head = nn.Sequential(nn.Conv2d(192,96,3,padding=1,bias=False),
                                       nn.GroupNorm(8,96), nn.SiLU(), nn.Conv2d(96,16,1))
        self.capacity_head = nn.Sequential(nn.Conv2d(36,32,1), nn.SiLU(), nn.Conv2d(32,6,1))
        self.register_buffer("descriptors", joint_descriptor_matrix())
        final = self.capacity_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            final.bias[:3].fill_(-math.log(2))

    def forward(self, pixel_values, target=None):
        rgb, z = pixel_values[:, :3], pixel_values[:, 3:].float()
        p = z.sigmoid()
        x = risk_features(rgb, z, p)
        pyramid = []
        for level in self.encoder:
            x = level(x)
            pyramid.append(x)
        grid = (z.shape[-2]//TILE, z.shape[-1]//TILE)
        pooled = torch.cat([F.adaptive_avg_pool2d(item, grid) for item in pyramid], dim=1)
        log_risk = self.risk_head(pooled).float().log_softmax(1)
        with torch.autocast(device_type=p.device.type, enabled=False):
            q = log_risk.detach().exp()
            features = torch.einsum("bcij,cd->bdij", q, self.descriptors)
            # Preserve -log(2) at initialization even when the encoder uses AMP.
            raw = self.capacity_head(torch.cat((q, features), dim=1))
            mu = capacity(F.interpolate(raw, size=p.shape[-2:], mode="bilinear", align_corners=False))
            probability = sorted_choquet(p, mu)
            logits = probability.clamp(EPSILON, 1-EPSILON).logit()[:, None]
            losses = (None, None)
            if target is not None:
                y = target.float()
                axes = (1,2)
                dice = 1-(2*(probability*y).sum(axes)+1)/(probability.sum(axes)+y.sum(axes)+1)
                segmentation = F.binary_cross_entropy_with_logits(logits[:,0], y) + dice.mean()
                histogram, valid = joint_target(p, y)
                losses = segmentation, risk_loss(log_risk, histogram, valid)
        return SimpleNamespace(logits=logits, probability=probability, log_risk=log_risk, raw_capacity=raw,
                               segmentation_loss=losses[0], risk_loss=losses[1])
