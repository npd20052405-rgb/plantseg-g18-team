"""Binary BCE + Dice loss and native-coordinate segmentation metrics."""
import math
from collections import Counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

KERNEL = np.ones((3, 3), dtype=np.uint8)
TOLERANCES = (1, 2, 3, 5, .0025, .005, .0075, .01)


def loss_parts(logits, target):
    if logits.shape != target.shape:
        raise ValueError("BCE and Dice require matching [N,H,W] logits and labels")
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits,target,reduction="none").flatten(1).mean(1)
    probability, truth = logits.sigmoid().flatten(1), target.flatten(1)
    dice = 1 - (2*(probability*truth).sum(1)+1)/(probability.sum(1)+truth.sum(1)+1)
    return bce + dice, bce, dice


def _erode(mask, pixels):
    return cv2.erode(mask.astype(np.uint8),KERNEL,iterations=pixels,
                     borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def _distance(edge):
    if not edge.any():
        return np.full(edge.shape,np.inf,dtype=np.float32)
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def counts(prediction, truth, boundaries=False):
    p,g = np.asarray(prediction),np.asarray(truth)
    if p.shape != g.shape or p.ndim != 2:
        raise ValueError("Metric masks must be same-shaped 2D arrays")
    n = np.count_nonzero
    if p.dtype != bool and not np.isin(p,(0,1)).all():
        raise ValueError("Nonbinary prediction")
    if not np.isin(g,(0,1,255)).all():
        raise ValueError("Nonbinary target")
    valid = g != 255
    if not valid.any():
        raise ValueError("No evaluable target pixels")
    p,g = (p==1)&valid,g==1
    result = {"tp":int(n(p&g)),"fp":int(n(p&~g)),"fn":int(n(~p&g)),
              "tn":int(n(~p&~g&valid))}
    if not boundaries:
        return result
    pe,ge = p & ~_erode(p,1), g & ~_erode(g,1)
    ignored = None if valid.all() else _distance(~valid)
    pd,gd = _distance(pe),_distance(ge)
    diagonal = math.hypot(*p.shape)
    for tol in TOLERANCES:
        name = f"bf1_{tol}px" if isinstance(tol,int) else f"bf1_{tol*100:g}pct"
        radius = tol if isinstance(tol,int) else max(1,round(tol*diagonal))
        if ignored is None:
            a,b,da,db = pe,ge,pd,gd
        else:
            a,b = pe&(ignored>radius),ge&(ignored>radius)
            da,db = _distance(a),_distance(b)
        result.update({name+"_p":int(n(a)),name+"_g":int(n(b)),
                       name+"_mp":int(n(a&(db<=radius))),name+"_mg":int(n(b&(da<=radius)))})
    d = max(1,round(.02*diagonal))
    eligible = True if ignored is None else ignored > d
    a,b = (p & ~_erode(p,d)) & eligible, (g & ~_erode(g,d)) & eligible
    result.update(biou_intersection=int(n(a&b)),biou_union=int(n(a|b)))
    return result


def scores(record):
    tp,fp,fn,tn = (record[k] for k in ("tp","fp","fn","tn"))
    size = tp+fp+fn
    empty = float(size==0)
    out = {"dice":2*tp/(2*tp+fp+fn) if size else 1.,
           "iou":tp/size if size else 1.,
           "precision":tp/(tp+fp) if tp+fp else empty,
           "recall":tp/(tp+fn) if tp+fn else empty}
    bg_union = tn+fp+fn
    out["miou"] = (out["iou"]+(tn/bg_union if bg_union else 1.))/2
    if "biou_union" in record:
        denominator = record["biou_union"]
        out["boundary_iou_2pct"] = record["biou_intersection"]/denominator if denominator else 1.
    for name in (k[:-2] for k in record if k.startswith("bf1_") and k.endswith("_p")):
        p,g,mp,mg = (record[name+s] for s in ("_p","_g","_mp","_mg"))
        precision,recall = (mp/p if p else 0.),(mg/g if g else 0.)
        out[name] = 2*precision*recall/(precision+recall) if mp and mg else float(p==g==0)
    return out


def aggregate(records):
    if not records:
        raise ValueError("No metrics to aggregate")
    total = Counter()
    for r in records:
        total.update(r)
    per_image = [scores(row) for row in records]
    return {"images":len(records),"micro":scores(total),
            "macro":{k:sum(row[k] for row in per_image)/len(per_image) for k in per_image[0]}}
