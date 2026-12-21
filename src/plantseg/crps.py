"""Training-only Component–Ring Paired Supervision for binary segmentation."""

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def component_rings(mask):
    """Euclidean dilation; assign overlap to nearest eligible component, then lowest ID."""
    mask = np.asarray(mask, dtype=np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    background = cv2.dilate(mask, cross) == 0
    owner = np.zeros(mask.shape, dtype=np.int32)
    distance = np.full(mask.shape, np.inf, dtype=np.float32)
    h, w = mask.shape
    for i in range(1, n):
        x, y, width, height, area = (int(v) for v in stats[i])
        r = min(9, max(3, math.ceil(math.sqrt(area / math.pi))))
        window = np.s_[max(0,y-r):min(h,y+height+r), max(0,x-r):min(w,x+width+r)]
        available = background[window]
        if not available.any():
            continue
        d = cv2.distanceTransform((labels[window] != i).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        current = distance[window]
        take = available & (d <= r) & (d < current)
        current[take] = d[take]
        owner[window][take] = i
    return labels, stats, owner


def sample_pairs(mask, rng, max_components=16, max_pixels=32):
    labels, stats, owners = component_rings(mask)
    available = np.bincount(owners.ravel(), minlength=len(stats))
    strata = [[] for _ in range(4)]
    for i in range(1, len(stats)):
        if available[i]:
            strata[np.searchsorted((32,256,1024),stats[i,cv2.CC_STAT_AREA],side='right')].append(i)
    for bucket in strata:
        rng.shuffle(bucket)
    selected = []
    while len(selected) < max_components and any(strata):
        for bucket in strata:
            if bucket and len(selected) < max_components:
                selected.append(bucket.pop())
    pairs = []
    for i in selected:
        pos = np.flatnonzero(labels.ravel()==i)
        neg = np.flatnonzero(owners.ravel()==i)
        pairs.append((rng.choice(pos,min(len(pos),max_pixels),replace=False),
                      rng.choice(neg,min(len(neg),max_pixels),replace=False)))
    return pairs


def pack_pairs(masks, rng, max_components=16, max_pixels=32):
    records = []
    for i, mask in enumerate(masks):
        for pos, neg in sample_pairs(mask,rng,max_components,max_pixels):
            padded = np.full((2,max_pixels),-1,dtype=np.int64)
            padded[0,:len(pos)] = pos
            padded[1,:len(neg)] = neg
            records.append(np.r_[i,padded.ravel()])
    return torch.from_numpy(np.stack(records)) if records else None


def auxiliary(logits, packed, eta=.25, margin=.50):
    """Return one loss per image, averaging its valid pairs. Empty images contribute zero."""
    per_image = logits[:,0,0].float()*0
    if packed is None:
        return per_image
    packed = packed.to(logits.device)
    image = packed[:,0]
    pos_index, neg_index = packed[:,1:].chunk(2,dim=1)
    flat = logits.float().flatten(1)
    pos = flat[image[:,None],pos_index.clamp_min(0)]
    neg = flat[image[:,None],neg_index.clamp_min(0)]
    pos_valid, neg_valid = pos_index>=0, neg_index>=0
    pos_count, neg_count = pos_valid.sum(1), neg_valid.sum(1)
    p = (F.softplus(-pos)*pos_valid).sum(1)/pos_count
    q = (F.softplus(neg)*neg_valid).sum(1)/neg_count
    a = (pos*pos_valid).sum(1)/pos_count
    hard = neg.masked_fill(~neg_valid,-torch.inf).sort(dim=1,descending=True).values
    # The top quartile uses ceil(k/4), including at least one valid negative.
    top = (neg_count+3)//4
    keep = torch.arange(hard.shape[1],device=logits.device)[None,:]<top[:,None]
    b = hard.masked_fill(~keep,0).sum(1)/top
    loss = (p+q)/2 + eta*F.softplus(margin-a+b)
    denom = torch.zeros_like(per_image).scatter_add(0,image,torch.ones_like(loss)).clamp_min(1)
    return per_image.scatter_add(0,image,loss)/denom
