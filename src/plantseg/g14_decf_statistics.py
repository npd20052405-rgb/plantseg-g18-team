"""Streaming canonical-grid summaries for G14. No model fitting."""
from collections import defaultdict

import numpy as np

ALPHAS = (0., .25, .5, .75, 1.)
BANDS = ("under1", "1_to_5", "5_to_10", "atleast10")
STATES = ("both_wrong", "B_only_correct", "A_only_correct", "both_correct")
CONF_BINS = 15
RESIDUAL_BINS = 1024
RESIDUAL_LIMIT = 16.
HIGH = (.90, .95, .99)


def ratio(x, n):
    return float(x/n) if n else None


def band(fraction):
    return BANDS[np.searchsorted([.01,.05,.10],fraction,side="right")]


def grouped(code, n, *weights):
    code = code.ravel()
    return np.array([np.bincount(code, minlength=n),
                     *(np.bincount(code, weights=w.ravel(), minlength=n) for w in weights)])


def gap_row(label, epoch, monitor, validation, monitor_bce, val_bce):
    monitor_soft, val_soft = monitor-monitor_bce, validation-val_bce
    gap = validation-monitor
    return dict(model=label,epoch=epoch,monitor_loss=monitor,val_loss=validation,monitor_bce=monitor_bce,
                val_bce=val_bce,monitor_soft_dice=monitor_soft,val_soft_dice=val_soft,
                signed_bce_gap=val_bce-monitor_bce,signed_soft_dice_gap=val_soft-monitor_soft,
                signed_total_gap=gap,absolute_total_gap=abs(gap))


class Book:
    def __init__(self):
        self.arrays = defaultdict(dict)

    def add(self, category, key, values, maximum=False):
        book = self.arrays[category]
        if key not in book:
            book[key] = values.copy()
        elif maximum:
            np.maximum(book[key],values,out=book[key])
        else:
            book[key] += values

    def add_band(self, category, key, values):
        split,b = key
        for cohort in (split,"train_full") if split != "val" else (split,):
            for group in (b,"all"):
                self.add(category,(cohort,group),values)

    def expert(self, split, group, y, a, b):
        right_a, right_b = (a>=.5)==y,(b>=.5)==y
        state = 2*right_a.astype(np.int8)+right_b
        disagreement = (a>=.5)!=(b>=.5)
        info = np.array([1,y.size,y.sum(),(~right_a).sum(),(~right_b).sum(),
                         (state==0).sum(),(state!=3).sum(),disagreement.sum()])
        self.add_band("distribution",(split,group),info)
        for label, p in (("A",a),("B",b)):
            for kind, value in (("lesion_probability",p),("top_confidence",np.maximum(p,1-p))):
                idx = np.minimum((value*CONF_BINS).astype(np.int16),CONF_BINS-1)
                data = grouped(idx,CONF_BINS,value,y)
                self.add_band(f"distribution:{label}:{kind}",(split,group),data)
        return state,disagreement

    def endpoint(self, model, split, y, p, loss, disagreement):
        key = (model,split)
        pred = p >= .5
        right = pred == y
        top = np.where(pred,p,1-p)
        sq = (p-y)**2
        outcome = 2*y.astype(np.int8)+pred
        self.add("outcome",key,grouped(outcome,4,top,loss,sq,*(top>=threshold for threshold in HIGH)))
        region = 2*disagreement.astype(np.int8)+y
        self.add("regions",key,grouped(region,4,loss,top,~right,pred&~y,~pred&y))
        for tag, value, target, subset in [
            ("top_all",top,right,None),("top_gt_background",top,right,~y),("top_gt_lesion",top,right,y),
            ("lesion_ovr",p,y,None),("background_ovr",1-p,~y,None),
        ]:
            if subset is not None:
                value,target = value[subset],target[subset]
            idx = np.minimum((value*CONF_BINS).astype(np.int16),CONF_BINS-1)
            self.add("reliability",(*key,tag),grouped(idx,CONF_BINS,value,target))
        idx = outcome*CONF_BINS+np.minimum((top*CONF_BINS).astype(np.int8),CONF_BINS-1)
        self.add("confidence_hist",key,grouped(idx,CONF_BINS*4)[0].reshape(4,-1))

    def transitions(self, model, split, group, y, p0, p1, expert_state, disagreement, residual, delta_bce):
        reference_correct = (p0>=.5)==y
        final_correct = (p1>=.5)==y
        change = 2*reference_correct.astype(np.int8)+final_correct
        code = 16*y.astype(np.int8)+4*expert_state+change
        self.add("transitions",(model,split),grouped(code,32)[0].reshape(2,4,4))
        context = 8*disagreement.astype(np.int16)+4*y.astype(np.int8)+change
        summary = grouped(context,16,residual,abs(residual),residual**2,delta_bce,delta_bce*(change==2))
        edges = np.linspace(-RESIDUAL_LIMIT,RESIDUAL_LIMIT,RESIDUAL_BINS+1)
        idx = np.searchsorted(edges,residual,side="right")
        hist = np.bincount((context*(RESIDUAL_BINS+2)+idx).ravel(),minlength=16*(RESIDUAL_BINS+2)).reshape(16,-1)
        maximum = np.zeros(16)
        np.maximum.at(maximum,context.ravel(),abs(residual).ravel())
        for group_name in (group,"all"):
            key = (model,split,group_name)
            self.add("residual_summary",key,summary)
            self.add("residual_hist",key,hist)
            self.add("residual_max",key,maximum,maximum=True)


def calibration_row(counts):
    n,p,y = counts
    return dict(pixels=int(n.sum()),ece=ratio(abs(p-y).sum(),n.sum()),
                mean_probability=ratio(p.sum(),n.sum()),observed_rate=ratio(y.sum(),n.sum()))


def quantile(counts, frac, lower, step):
    total = counts.sum()
    if not total:
        return None
    cumulative = counts.cumsum()
    target = 1+(total-1)*frac
    idx = int(np.searchsorted(cumulative,target))
    if idx == len(counts)-1 or (idx==0 and lower<0):
        return None
    before = cumulative[idx-1] if idx else 0
    width_index = idx-1 if lower<0 else idx
    return float(lower+step*(width_index+(target-before)/counts[idx]))


def residual_rows(book):
    for key, data in book.arrays["residual_summary"].items():
        model,split,group = key
        histogram = book.arrays["residual_hist"][key]
        maxima = book.arrays["residual_max"][key]
        for route,start in (("JER",0),("DCR",8)):
            subsets = {"all":range(8),"foreground":range(4,8),"background":range(4),
                       "E1_correct":(2,3,6,7),"E1_wrong":(0,1,4,5),
                       "corrected":(1,5),"new_wrong":(2,6),"preserved":(3,7),"persistent_wrong":(0,4)}
            for label,indices in subsets.items():
                selected=[start+i for i in indices]
                n,signed,absolute,squares,bce,damage = data[:,selected].sum(1)
                if not n:
                    continue
                hist = histogram[selected].sum(0)
                abs_hist = hist[1+RESIDUAL_BINS//2:-1]+hist[1:1+RESIDUAL_BINS//2][::-1]
                abs_hist = np.r_[abs_hist,hist[0]+hist[-1]]
                step = 2*RESIDUAL_LIMIT/RESIDUAL_BINS
                yield dict(model=model,split=split,group=group,route=route,subset=label,pixels=int(n),
                     mean=signed/n,mean_abs=absolute/n,std=np.sqrt(max(0,squares/n-(signed/n)**2)),
                     signed_median=quantile(hist,.50,-RESIDUAL_LIMIT,step),
                     abs_median=quantile(abs_hist,.50,0,step),abs_p90=quantile(abs_hist,.90,0,step),
                     abs_p95=quantile(abs_hist,.95,0,step),abs_p99=quantile(abs_hist,.99,0,step),
                     max_abs=maxima[selected].max(),hist_overflow=int(hist[0]+hist[-1]),
                     mean_bce_change=bce/n,global_bce_change_from_new_wrong=damage/(data[0].sum()))


def confidence_rows(book):
    for (model,split,scope), hist in book.arrays["reliability"].items():
        base = dict(model=model,split=split,scope=scope)
        yield dict(**base,kind="ece",**calibration_row(hist))
        for i,(n,p,y) in enumerate(hist.T):
            yield dict(**base,kind="reliability",bin=i,lower=i/CONF_BINS,upper=(i+1)/CONF_BINS,
                       pixels=int(n),mean_probability=ratio(p,n),observed_rate=ratio(y,n))
    for key, data in book.arrays["outcome"].items():
        model,split = key
        hist = book.arrays["confidence_hist"][key]
        slices = {"all":(0,1,2,3),"GT_background":(0,1),"GT_lesion":(2,3),
                  "TN":(0,),"FP":(1,),"FN":(2,),"TP":(3,),"errors":(1,2)}
        for scope, idx in slices.items():
            n,c,bce,brier,*_ = data[:,idx].sum(1)
            errors = [i for i in idx if i in (1,2)]
            wrong_count = data[0,errors].sum()
            common = dict(model=model,split=split,scope=scope)
            row = dict(**common,kind="outcome",pixels=int(n),mean_confidence=ratio(c,n),bce=ratio(bce,n),
                       brier=ratio(brier,n),wrong_pixels=int(wrong_count),error_rate=ratio(wrong_count,n),
                       fraction_all_pixels=ratio(n,data[0].sum()))
            for offset,t in enumerate(HIGH):
                cutoff = int(t*100)
                value = int(data[4+offset,errors].sum())
                row.update({f"wrong_ge{cutoff}_pixels":value,f"wrong_ge{cutoff}_per_error":ratio(value,wrong_count),
                            f"wrong_ge{cutoff}_per_pixel":ratio(value,n)})
            yield row
            for i,count in enumerate(hist[list(idx)].sum(0)):
                yield dict(**common,kind="confidence_hist",bin=i,lower=i/CONF_BINS,upper=(i+1)/CONF_BINS,
                           pixels=int(count),frequency=ratio(count,n))


def region_rows(book):
    for (model,split), arr in book.arrays["regions"].items():
        for region,j in (("agreement",0),("disagreement",2)):
            for label, indices in (("all",(j,j+1)),("background",(j,)),("lesion",(j+1,))):
                n,bce,conf,errors,fp,fn = arr[:,indices].sum(1)
                pop = arr[0].sum()
                yield dict(model=model,split=split,region=region,label=label,pixels=int(n),
                           prevalence=ratio(n,pop),bce_conditional=ratio(bce,n),bce_global_contribution=ratio(bce,pop),
                           mean_confidence=ratio(conf,n),errors=int(errors),error_rate=ratio(errors,n),fp=int(fp),fn=int(fn))


def transition_rows(book):
    for (model,split),arr in book.arrays["transitions"].items():
        for state,i in zip(STATES,range(4),strict=True):
            for label,j in (("background",0),("lesion",1)):
                persist,fixed,added,kept = map(int,arr[j,i])
                n = persist+fixed+added+kept
                yield dict(model=model,split=split,grid="canonical",state=state,label=label,pixels=n,
                           e1_wrong=persist+fixed,e1_correct=added+kept,fixed=fixed,new_errors=added,
                           preserved=kept,net_fixed=fixed-added,recovery_rate=ratio(fixed,persist+fixed),
                           new_error_rate=ratio(added,added+kept),preservation_rate=ratio(kept,added+kept),
                           net_rate=ratio(fixed-added,n),fixed_fp=fixed if j==0 else 0,fixed_fn=fixed if j==1 else 0,
                           new_fp=added if j==0 else 0,new_fn=added if j==1 else 0)


def distribution_rows(book):
    for (split,group), values in book.arrays["distribution"].items():
        n,pixels,lesion,err_a,err_b,joint,either,disagree = map(int,values)
        all_images = int(book.arrays["distribution"][(split,"all")][0])
        yield dict(kind="summary",split=split,group=group,images=n,image_fraction=n/all_images,pixels=pixels,
                   lesion_pixels=lesion,lesion_prevalence=ratio(lesion,pixels),a_errors=err_a,b_errors=err_b,
                   a_error_rate=ratio(err_a,pixels),b_error_rate=ratio(err_b,pixels),joint_errors=joint,
                   joint_error_rate=ratio(joint,pixels),disagreement_pixels=disagree,
                   disagreement_prevalence=ratio(disagree,pixels),error_jaccard=ratio(joint,either))
        for expert in ("A","B"):
            for kind in ("lesion_probability","top_confidence"):
                data=book.arrays[f"distribution:{expert}:{kind}"][split,group]
                for i,(count,p,_) in enumerate(data.T):
                    yield dict(kind=kind,split=split,group=group,expert=expert,bin=i,lower=i/CONF_BINS,
                               upper=(i+1)/CONF_BINS,pixels=int(count),mean_probability=ratio(p,count),
                               frequency=ratio(count,pixels))
