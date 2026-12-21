"""Frozen feature definitions, eight error heads and Meta-Cal fits."""
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from .g4_metrics import loss_parts
from .g11_complementarity import soft_vote

HEADS = {f"H{i}":(7 if i==0 else 12 if i==1 else 16,1 if i<3 else 3,2 if 4<=i<=6 else 1)
         for i in range(8)}
META = ("meta_fit","meta_cal","meta_policy")


def split_meta(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["split"]!="train" or row["partition"]!="meta_train" or not row["isolation_group"]:
            raise ValueError("Invalid Meta-Train provenance")
        groups[row["isolation_group"]].append(row)
    target = np.array([.70,.15,.15])*len(rows)
    count = np.zeros(3,dtype=int)
    ordered = sorted(groups)
    ordered = sorted(np.random.default_rng(42).permutation(ordered),key=lambda k:-len(groups[k]))
    result = {key:[] for key in META}
    for key in ordered:
        size = len(groups[key])
        index = int(np.argmin((2*(count-target)*size+size**2)/np.maximum(target,1)))
        result[META[index]].extend(groups[key])
        count[index] += size
    if not all(result.values()) or len({r["key"] for r in rows})!=len(rows):
        raise ValueError("Invalid Meta partition")
    return {k:sorted(v,key=lambda r:r["key"]) for k,v in result.items()}


def make_head(code):
    inputs,kernel,outputs = HEADS[code]
    pad = kernel//2
    return nn.Sequential(nn.Conv2d(inputs,32,kernel,padding=pad),nn.ReLU(),
                         nn.Conv2d(32,32,kernel,padding=pad),nn.ReLU(),nn.Conv2d(32,outputs,1))


def evidence(a,b,g,t,global_only=False):
    logits = soft_vote(torch.as_tensor(np.stack((a,b)),dtype=torch.float32)).numpy()
    pa,pb,p0,pg,pt = (torch.as_tensor(z).float().sigmoid().numpy() for z in (a,b,logits,g,t))
    h0 = p0>=.5
    d = (pa>=.5)!=(pb>=.5)
    if global_only:
        pt = pg
    c = ~d & (((pg>=.5)!=h0) | ((pt>=.5)!=h0))
    return dict(z0=logits,pa=pa,pb=pb,p0=p0,pg=pg,pt=pt,h0=h0,D=d,C=c,U=d|c)


def features(code,m,rgb):
    pa,pb,p0,h0,d,pg,pt = (m[k] for k in ("pa","pb","p0","h0","D","pg","pt"))
    x = np.clip(p0,1e-7,1-1e-7)
    entropy = -(x*np.log(x)+(1-x)*np.log1p(-x))/np.log(2)
    channels = [pa,pb,p0,h0,d,abs(pa-pb),entropy]
    if code!="H0":
        channels += [pg,pt,abs(pg-pt),abs(pg-p0),abs(pt-p0)]
    if code not in {"H0","H1"}:
        color = rgb.astype(np.float32)/255
        gray = cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
        gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
        channels.extend([*np.moveaxis(color,2,0),np.clip(np.hypot(gx,gy)/(4*np.sqrt(2)),0,1)])
    return np.stack(channels,dtype=np.float32)


def error_logit(code,z,h0):
    if code=="H7":
        return (1-2*h0.float())*z[:,0]
    if code in {"H4","H5","H6"}:
        return torch.where(h0,z[:,1],z[:,0])
    return z[:,0]


def objective(code,z,h0,truth):
    if code=="H7":
        return loss_parts(z[:,0],truth)[0]
    return F.binary_cross_entropy_with_logits(error_logit(code,z,h0).float(),(truth.bool()!=h0).float(),
                                               reduction="none").flatten(1).mean(1)


def sample_pixels(key,size):
    from hashlib import sha256
    seed = int.from_bytes(sha256(("42:"+key).encode()).digest()[:8],"little")
    return np.random.default_rng(seed).choice(size,min(size,8192),replace=False)


def calibration_fit(samples):
    if not samples:
        raise ValueError("Empty calibration set")
    data = np.concatenate(samples)
    # Columns: logit, error label, E1 state, image index, equal-image weight.
    def fit(subset):
        if not len(subset):
            return None
        z,y,_,images,w = subset.T
        if len(np.unique(images))<10 or min(y.sum(),len(y)-y.sum())<100:
            return None
        w = w/w.sum()
        def loss(par):
            logit = par[0]*z+par[1]
            grad = w*(expit(logit)-y)
            return float(np.sum(w*(np.logaddexp(0,logit)-y*logit))), np.array([grad@z,grad.sum()])
        answer = minimize(loss,[1.,0.],jac=True,bounds=[(1e-6,None),(None,None)],method="L-BFGS-B")
        return answer.x.tolist() if answer.success and np.isfinite(answer.x).all() else None
    pooled = fit(data)
    result = {}
    for h in (0,1):
        own = fit(data[data[:,2]==h])
        result[str(h)] = dict(ab=own or pooled or [1.,0.],mode="state" if own else "pooled" if pooled else "identity")
    return result


def calibrated(z,h0,model):
    coefficients = np.array([model["0"]["ab"],model["1"]["ab"]])
    return expit(np.where(h0,coefficients[1,0]*z+coefficients[1,1],coefficients[0,0]*z+coefficients[0,1]))


def reliability(y,p,w=None):
    w = np.ones(y.size) if w is None else np.asarray(w)
    squared = np.average((p-y)**2,weights=w)
    clipped = np.clip(p,1e-7,1-1e-7)
    nll = np.average(-y*np.log(clipped)-(1-y)*np.log1p(-clipped),weights=w)
    bins = np.minimum((10*p).astype(int),9)
    residual = np.bincount(bins,weights=w*(p-y),minlength=10)
    return dict(brier=float(squared),nll=float(nll),ece=float(abs(residual).sum()/w.sum()))
