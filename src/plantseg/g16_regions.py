"""Disagreement candidates and exact per-image canonical Dice optimization."""
import cv2
import numpy as np


def candidates(a, b):
    na,la = cv2.connectedComponents((a & ~b).astype("uint8"),connectivity=8)
    nb,lb = cv2.connectedComponents((~a & b).astype("uint8"),connectivity=8)
    assert not np.any((la!=0)&(lb!=0))
    labels = np.where(lb,lb+na-1,la)
    return labels,np.r_[np.ones(na-1,dtype=bool),np.zeros(nb-1,dtype=bool)]


def sum_regions(labels,k,weights=None):
    return np.bincount(labels.ravel(),None if weights is None else weights.ravel(),minlength=k+1)[1:]


def deltas(labels,a_positive,truth,baseline):
    k = len(a_positive)
    area = sum_regions(labels,k)
    t = sum_regions(labels,k,truth).astype("int64")
    t0 = sum_regions(labels,k,truth&baseline).astype("int64")
    p0 = sum_regions(labels,k,baseline).astype("int64")
    zero = np.zeros(k,dtype="int64")
    dt = np.column_stack((zero,t*a_positive-t0,t*~a_positive-t0))
    dp = np.column_stack((zero,area*a_positive-p0,area*~a_positive-p0))
    return area,dt,dp


def oracle_overlap(tp, predicted, target, dt, dp):
    """Exact integer Dinkelbach steps for TP/(predicted + target)."""
    ix = np.arange(len(dt))
    if target==0:
        return np.argmin(dp,axis=1),0
    numerator,denominator = tp,predicted+target
    steps = 0
    while True:
        actions = np.argmax(denominator*dt-numerator*dp,axis=1)
        t = tp+int(dt[ix,actions].sum())
        d = predicted+target+int(dp[ix,actions].sum())
        assert d>0
        steps += 1
        improvement = denominator*t-numerator*d
        assert improvement>=0
        if improvement==0:
            return actions,steps
        numerator,denominator = t,d


def descriptors(rgb, labels, probs, area):
    k = len(area)
    if not k:
        return {}
    a,b = probs
    edge = np.pad(labels,1)
    n = labels.shape[0]
    m = labels.shape[1]
    perimeter = sum(sum_regions(labels,k,labels!=neighbor) for neighbor in
                    (edge[:n,1:m+1],edge[2:,1:m+1],edge[1:n+1,:m],edge[1:n+1,2:]))
    def mean(x):
        return sum_regions(labels,k,x)/area
    def smooth(x):
        return cv2.blur(x,(9,9),borderType=cv2.BORDER_REFLECT_101)
    color = rgb.astype("float32")/255
    lab = cv2.cvtColor(color,cv2.COLOR_RGB2LAB)/np.array([100,128,128],np.float32)
    gray = cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
    p = np.clip(probs,1e-7,1-1e-7)
    entropy = -(p*np.log(p)+(1-p)*np.log1p(-p))/np.log(2.)
    return {"area":area,"perimeter":perimeter,"compactness":4*np.pi*area/perimeter**2,
            "a_prob":mean(a),"b_prob":mean(b),
            "a_std":np.sqrt(np.maximum(0,mean(a*a)-mean(a)**2)),
            "b_std":np.sqrt(np.maximum(0,mean(b*b)-mean(b)**2)),
            "entropy":mean(entropy.mean(0)),"prob_diff":mean(abs(a-b)),
            "rgb_contrast":mean(np.abs(color-smooth(color)).mean(2)),
            "lab_contrast":mean(np.abs(lab-smooth(lab)).mean(2)),
            "texture_std":mean(np.sqrt(np.maximum(0,smooth(gray**2)-smooth(gray)**2))),
            "nearby_agreement":mean(smooth((labels==0).astype("float32")))}
