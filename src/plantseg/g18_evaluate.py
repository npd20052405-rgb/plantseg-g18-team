"""Native evaluator, Meta-only heads/policies, and paired G18 reporting."""
from collections import defaultdict
from io import BytesIO
import math
import time
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image,ImageOps
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from . import g11_complementarity as g11, g18_error as error, g18_local as local, g18_policy as policy
from .clean_v1 import load_pair
from .g4_metrics import _erode,loss_parts,scores
from .g4_train import resized
from .g7_crps import member_guard,require
from .g17_protocol import G4,immutable_json,put_csv
from .g18_training import RUN,OUT


class MapBank:
    def __init__(self,paths,keys,views=None):
        self.arrays = [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
        self.ids = {key:i for i,key in enumerate(keys)}
        self.views = views
        require(len(self.ids)==len(keys) and all(len(x)==len(keys) and x.shape[-2:]==(512,512)
                and x.dtype==np.float32 for x in self.arrays),"Cache IDs, shape or dtype differ")

    def item(self,key):
        index = self.ids[key]
        return [a[index] for a in self.arrays] if self.views is None else dict(zip(
            self.views,self.arrays[0][index],strict=True))


class Images:
    def __init__(self,archive,experts,locals):
        self.archive,self.experts,self.locals = archive,experts,locals

    def get(self,raw,row):
        member_guard(row)
        key = row["key"]
        rgb,native = load_pair(raw,row)
        values = {name+view:z for name,bank in self.locals.items() for view,z in bank.item(key).items()}
        a,b = self.experts.item(key)
        require(all(np.isfinite(x).all() for x in (a,b,*values.values())),"Nonfinite cache prediction")
        rgb512 = local.rgb_array(rgb,512)
        truth = local.mask_array(native,512).astype(bool)
        return rgb512,native.astype(bool),truth,(a,b),values


def view(pair,z,name="L2",global_only=False):
    base = pair[0]
    g = z.get(name+"g",base)
    t = z.get(name+"t",g)
    return error.evidence(*pair,g,t,global_only)


def head_view(code,pair,z):
    return view(pair,z,"L1" if code=="H5" else "L2",global_only=code=="H6")


def head_forward(model,code,rgb,m):
    x = torch.from_numpy(error.features(code,m,rgb))[None].cuda()
    h0 = torch.from_numpy(m["h0"])[None].cuda()
    predicted = model(x)
    return error.error_logit(code,predicted,h0)[0].detach().cpu().numpy(),predicted[0,0].detach().cpu().numpy()


def select_keys(rows,expected):
    require(len(rows)==len({r["key"] for r in rows}) and {r["key"] for r in rows}==expected,"Unexpected evaluation IDs")


def pixel_score(logits,native,truth,edge=None):
    tensor = torch.from_numpy(np.ascontiguousarray(logits))[None,None]
    prediction = (resized(tensor,native.shape)[0].sigmoid()>=.5).numpy()
    if edge is None:
        counts = g11.metrics.counts(prediction,native)
    else:
        counts = g11.boundary_counts(prediction,native,*edge)
    total,bce,dice = loss_parts(tensor[:,0],torch.from_numpy(truth)[None])
    return dict(**scores(counts),loss=float(total[0]),bce=float(bce[0]),soft_dice_loss=float(dice[0]),
                **{k:counts[k] for k in ("tp","fp","fn","tn")}),prediction


def component_scores(native,prediction,components=None):
    if components is None:
        n,labels,stats,_ = cv2.connectedComponentsWithStats(native.astype("uint8"),connectivity=8)
    else:
        n,labels,stats = components
    hits = np.bincount(labels[prediction],minlength=n)[1:]
    areas = stats[1:,cv2.CC_STAT_AREA]
    tiny = areas/native.size<.01
    return dict(components=n-1,component_miss=int((hits==0).sum()),tiny_components=int(tiny.sum()),
                tiny_component_miss=int(((hits==0)&tiny).sum()))


def oracle(pair,z,truth,native):
    m = view(pair,z)
    base = m["h0"]
    wrong = truth!=base
    a,b = (expit(q)>=.5 for q in pair)
    joint_fn = (~a)&(~b)&truth
    joint_fp = a&b&~truth
    common = dict(pixels=truth.size,height=native.shape[0],width=native.shape[1],
                  native_supports_896=min(native.shape)>=896,lesion_fraction=float(native.mean()),
                  e1_errors=int(wrong.sum()),joint_fn=int(joint_fn.sum()),joint_fp=int(joint_fp.sum()),
                  new_regions=cv2.connectedComponents(m["C"].astype("uint8"),connectivity=8)[0]-1)
    for source,mask in (("D",m["D"]),("C",m["C"]),("U",m["U"])):
        recover = wrong&mask
        ideal = base^recover
        common.update({source+"_pixels":int(mask.sum()),source+"_errors":int(recover.sum()),
                       source+"_joint_fn":int((recover&joint_fn).sum()),source+"_joint_fp":int((recover&joint_fp).sum()),
                       source+"_oracle_dice":scores(g11.metrics.counts(ideal,truth))["dice"]})
    for name,p in (("global",m["pg"]),("tiled",m["pt"])):
        mistakes = (p>=.5)!=truth
        for label,value in (("a",a),("b",b)):
            other = value!=truth
            common[f"{name}_error_jaccard_{label}"] = int((mistakes&other).sum())/max(1,int((mistakes|other).sum()))
    return common


def feasibility(bank,rows,filename):
    if filename.is_file():
        return
    with ZipFile(bank.archive) as raw:
        all_rows = []
        for row in rows:
            _,native,truth,pair,z = bank.get(raw,row)
            all_rows.append(dict(key=row["key"],split=row["split"],**oracle(pair,z,truth,native)))
    put_csv(filename,all_rows)


def fit_head(code,bank,rows,identity):
    G4.seed_all(42)
    model = error.make_head(code).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    path = RUN/f"{code}.pt"
    history = []
    if path.is_file():
        saved = torch.load(path,map_location="cpu",weights_only=True)
        require(saved["identity"]==identity,"Error-head checkpoint provenance changed")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
    with ZipFile(bank.archive) as raw:
        for epoch in range(len(history)+1,13):
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for group in opt.param_groups:
                group["lr"] = .001*.5*(1+math.cos(math.pi*(epoch-1)/12))
            model.train()
            order = np.random.default_rng(42+epoch).permutation(len(rows))
            total = torch.zeros((),device="cuda")
            opt.zero_grad(set_to_none=True)
            for step,i in enumerate(order):
                rgb,_,truth,pair,z = bank.get(raw,rows[i])
                m = head_view(code,pair,z)
                x = torch.from_numpy(error.features(code,m,rgb))[None].cuda()
                target = torch.from_numpy(truth)[None].cuda()
                h0 = torch.from_numpy(m["h0"])[None].cuda()
                loss = error.objective(code,model(x),h0,target).mean()
                (loss/min(8,len(order)-(step//8)*8)).backward()
                total += loss.detach()
                if step%8==7 or step==len(order)-1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            history.append(dict(epoch=epoch,loss=float(total/len(rows)),elapsed_s=time.perf_counter()-start,
                                peak_mib=torch.cuda.max_memory_allocated()/2**20))
            G4.atomic(path,lambda f:torch.save(dict(identity=identity,model=model.state_dict(),
                optimizer=opt.state_dict(),history=history,epoch_seed_rule="42 + epoch"),f))
            G4.heartbeat(RUN,"RUNNING","fit_error_head",head=code,epoch=epoch,test_locked=True)
    put_csv(OUT/f"{code}_history.csv",history)
    return model.eval(),dict(parameters=sum(p.numel() for p in model.parameters()),sha=G4.digest(path),
                             fit_s=sum(r["elapsed_s"] for r in history),peak_mib=max(r["peak_mib"] for r in history))


@torch.inference_mode()
def calibrate(bank,rows,models):
    all_data = defaultdict(list)
    with ZipFile(bank.archive) as raw:
        for i,row in enumerate(rows):
            rgb,_,truth,pair,z = bank.get(raw,row)
            idx = error.sample_pixels(row["key"],truth.size)
            for code,model in models.items():
                m = head_view(code,pair,z)
                logits,_ = head_forward(model,code,rgb,m)
                h0 = m["h0"]
                all_data[code].append(np.column_stack((logits.ravel()[idx],(truth!=h0).ravel()[idx],h0.ravel()[idx],
                                                np.full(len(idx),i),np.full(len(idx),1/len(idx)))))
    records = {}
    for code,samples in all_data.items():
        fit = error.calibration_fit(samples)
        logits,label,state,_,weight = np.concatenate(samples).T
        records[code] = dict(model=fit,raw=error.reliability(label,expit(logits),weight),
            calibrated=error.reliability(label,error.calibrated(logits,state.astype(bool),fit),weight))
    return records


def score_candidates(code,m,raw_z,calibration,tau):
    r = expit(raw_z) if code=="R25" else error.calibrated(raw_z,m["h0"],calibration)
    return policy.repair(m,r,policy.SELECTIVE[code][1],tau,capped=code!="R23"),r


@torch.inference_mode()
def thresholds(bank,rows,models,calibration):
    accum = defaultdict(list)
    baseline = []
    with ZipFile(bank.archive) as raw:
        for row in rows:
            rgb,native,truth,pair,z = bank.get(raw,row)
            baseline.append(pixel_score(view(pair,z)["z0"],native,truth)[0])
            ready = {h:(head_view(h,pair,z),head_forward(model,h,rgb,head_view(h,pair,z))[0])
                     for h,model in models.items()}
            fraction = float(native.mean())
            for code,(head,_) in policy.SELECTIVE.items():
                if head not in ready or code in {"R23","R24"}:
                    continue
                m,logits = ready[head]
                for tau in policy.THRESHOLDS:
                    corrected,_ = score_candidates(code,m,logits,calibration[head]["model"],tau)
                    metrics,_ = pixel_score(corrected,native,truth)
                    accum[code,tau].append((metrics,fraction,int((corrected!=m["z0"]).sum())))
    reference = {name:float(np.mean([r[name] for r in baseline])) for name in ("dice","iou","loss")}
    output = {}
    for code in policy.SELECTIVE:
        scores_data = []
        for tau in policy.THRESHOLDS:
            entries = accum[code,tau]
            if not entries:
                continue
            measures = {k:float(np.mean([m[k] for m,_,_ in entries])) for k in reference}
            small = {f"dice_lt_{lim}":float(np.mean([m["dice"] for m,f,_ in entries if f<lim]))
                     for lim in (.01,.05) if any(f<lim for _,f,_ in entries)}
            scores_data.append(dict(tau=tau,corrections=sum(n for _,_,n in entries),**measures,**small))
        if scores_data:
            output[code] = dict(chosen=policy.pick_policy(scores_data,reference),grid=scores_data)
    if "R20" in output:
        output["R23"] = dict(chosen={"tau":output["R20"]["chosen"]["tau"]},rule="R20 threshold, cap removed")
        output["R24"] = dict(chosen={"tau":.5},rule="fixed threshold")
    return dict(baseline=reference,configurations=output,ids=[r["key"] for r in rows])


def dependencies(code):
    if code in policy.LOCAL_REQUIREMENTS:
        return policy.LOCAL_REQUIREMENTS[code]
    if code=="R00" or code=="R13":
        return ()
    return ("L1",) if code=="R26" else ("L2",)


def diagnostics(key,m,final,truth,r):
    pred = expit(final)>=.5
    e1_error = m["h0"]!=truth
    after = pred!=truth
    fixed,new = e1_error&~after,~e1_error&after
    a,b = m["pa"]>=.5,m["pb"]>=.5
    output = dict(fixed=int(fixed.sum()),new_errors=int(new.sum()),net=int(fixed.sum()-new.sum()),
                  changed=int((pred!=m["h0"]).sum()),candidate_pixels=int(m["U"].sum()),
                  candidate_changes=int(((pred!=m["h0"])&m["U"]).sum()),
                  joint_fn_fixed=int((fixed&truth&~a&~b).sum()),joint_fp_fixed=int((fixed&~truth&a&b).sum()),
                  high_conf_wrong=int((after&(np.abs(final)>=np.log(99))).sum()))
    if r is not None:
        idx = error.sample_pixels(key,truth.size)
        y,p = e1_error.ravel()[idx],r.ravel()[idx]
        output.update(error.reliability(y,p))
        if y.any() and not y.all():
            output.update(error_auroc=roc_auc_score(y,p),error_auprc=average_precision_score(y,p))
    return output


@torch.inference_mode()
def evaluate(protocol,bank,rows,monitor,models,calibration,choices,quality,identity):
    output = RUN/f"eval_{protocol}"
    output.mkdir(exist_ok=True)
    immutable_json(output/"identity.json",identity)
    requested = policy.PROTOCOLS[protocol]
    available = [code for code in requested if all(d in bank.locals for d in dependencies(code))
                 and (int(code[1:])<13 or (code=="R28" and "H7" in models) or code in choices)]
    blocked = [dict(protocol=protocol,code=code,method=policy.REGISTRY[code],status="BLOCKED",
                    reason="Required local checkpoint/cache or frozen head/policy unavailable")
               for code in requested if code not in available]
    head_codes = {policy.SELECTIVE[c][0] for c in available if c in policy.SELECTIVE}
    if "R28" in available:
        head_codes.add("H7")
    result = []
    with ZipFile(bank.archive) as raw:
        for offset in range(0,len(rows),16):
            block = rows[offset:offset+16]
            path = output/f"{offset:04d}.csv"
            if not path.is_file():
                batch = []
                for row in block:
                    key = row["key"]
                    rgb,native,truth,pair,z = bank.get(raw,row)
                    m = view(pair,z)
                    cached_heads = {}
                    for h in head_codes:
                        state = head_view(h,pair,z)
                        cached_heads[h] = state,*head_forward(models[h],h,rgb,state)
                    edge = native&~_erode(native,1)
                    near = cv2.dilate(edge.astype("uint8"),g11.RADIUS_2).astype(bool)
                    n,labels,stats,_ = cv2.connectedComponentsWithStats(native.astype("uint8"),connectivity=8)
                    for code in available:
                        r = None
                        if int(code[1:])<13:
                            final = policy.control(code,m,z)
                        elif code=="R28":
                            final = cached_heads["H7"][2]
                        else:
                            h,_ = policy.SELECTIVE[code]
                            state,logits,_ = cached_heads[h]
                            final,r = score_candidates(code,state,logits,calibration[h]["model"],choices[code]["chosen"]["tau"])
                        metric,pred = pixel_score(final,native,truth,(edge,near))
                        batch.append(dict(key=key,protocol=protocol,code=code,quality=all(quality[d] for d in dependencies(code)),
                            split="monitor" if key in monitor else "val",risk_group=row["risk_group"],
                            lesion_fraction=float(native.mean()),**metric,**component_scores(native,pred,(n,labels,stats)),
                            **diagnostics(key,m,final,truth,r)))
                put_csv(path,batch)
            saved = G4.rows(path)
            require(len(saved)==len(block)*len(available) and {(r["key"],r["code"]) for r in saved}==
                    {(r["key"],c) for r in block for c in available},"Evaluation chunk membership differs")
            result.extend(saved)
            if offset%128==0:
                G4.heartbeat(RUN,"RUNNING","evaluate_"+protocol,processed=offset+len(block),total=len(rows),test_locked=True)
    put_csv(OUT/f"{protocol}_per_image.csv",result)
    return result,blocked


def replay(bank,rows,monitor,expected):
    values = defaultdict(list)
    with ZipFile(bank.archive) as raw:
        for row in rows:
            _,native,truth,pair,z = bank.get(raw,row)
            edge = native&~_erode(native,1)
            near = cv2.dilate(edge.astype("uint8"),g11.RADIUS_2).astype(bool)
            stats,_ = pixel_score(view(pair,z)["z0"],native,truth,(edge,near))
            values["monitor" if row["key"] in monitor else "val"].append(stats)
    checks = []
    for split,records in values.items():
        require(len(records)==(749 if split=="val" else 512),"E1 replay misses images")
        for key in ("dice","iou","bf1_2px","loss"):
            observed = float(np.mean([item[key] for item in records]))
            reference = float(expected[split+"_"+key])
            checks.append(dict(split=split,metric=key,observed=observed,expected=reference,error=abs(observed-reference)))
    return checks


def aggregate(rows):
    result = {}
    for key in ("dice","iou","miou","bf1_2px","precision","recall","loss","bce","soft_dice_loss",
                "brier","nll","ece","error_auroc","error_auprc"):
        data = [float(r[key]) for r in rows if r.get(key,"")!=""]
        result[key] = float(np.mean(data)) if data else None
    for key in ("fp","fn","fixed","new_errors","net","changed","candidate_pixels","candidate_changes",
                "joint_fn_fixed","joint_fp_fixed","high_conf_wrong","components","component_miss",
                "tiny_components","tiny_component_miss"):
        result[key] = sum(int(r[key]) for r in rows)
    result["correction_precision"] = result["fixed"]/max(1,result["changed"])
    result["correction_coverage"] = result["candidate_changes"]/max(1,result["candidate_pixels"])
    return result


def summarize(protocol,rows,blocked):
    summaries,subgroups,paired = [],[],[]
    val = {}
    for code in policy.PROTOCOLS[protocol]:
        mon = [r for r in rows if r["split"]=="monitor" and r["code"]==code]
        res = [r for r in rows if r["split"]=="val" and r["code"]==code]
        if not res:
            continue
        require(len(mon)==512 and len(res)==749,"Incomplete G18 summary")
        a,b = aggregate(mon),aggregate(res)
        gaps = {k+"_gap":abs(a[k]-b[k]) for k in ("loss","dice","iou")}
        eligible = res[0]["quality"]=="True" and gaps["loss_gap"]<.1 and gaps["dice_gap"]<.1
        summaries.append(dict(protocol=protocol,code=code,method=policy.REGISTRY[code],
                              status="ELIGIBLE" if eligible else "UNRESTRICTED",
                              **gaps,**{"val_"+k:v for k,v in b.items()},**{"monitor_"+k:v for k,v in a.items()}))
        for limit in (.01,.05):
            subset = [r for r in res if float(r["lesion_fraction"])<limit]
            if subset:
                subgroups.append(dict(protocol=protocol,code=code,lesion_fraction_lt=limit,n=len(subset),**aggregate(subset)))
        val[code] = {r["key"]:r for r in res}
    keys = sorted(val["R00"])
    groups = defaultdict(list)
    for i,key in enumerate(keys):
        groups[val["R00"][key]["risk_group"] or key].append(i)
    groups = list(groups.values())
    draws = np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
    denominators = np.array([len(g) for g in groups])[draws].sum(1)
    for a,b in [("R20",x) for x in ("R00","R07","R08","R09","R10","R11","R12","R19","R21","R22","R23","R24","R25","R26","R27","R29")]:
        if a not in val or b not in val:
            continue
        for metric in ("dice","iou","bf1_2px"):
            delta = np.array([float(val[a][key][metric])-float(val[b][key][metric]) for key in keys])
            totals = np.array([delta[g].sum() for g in groups])
            lo,hi = np.quantile(totals[draws].sum(1)/denominators,[.025,.975])
            paired.append(dict(protocol=protocol,candidate=a,reference=b,metric=metric,
                               delta=float(delta.mean()),lo=float(lo),hi=float(hi),resamples=2000))
    return summaries+blocked,subgroups,paired


@torch.inference_mode()
def benchmark_system(experts,local_net,head,calibrator,tau,rows,archive):
    """Wall-clock latency on native archive samples with all three models resident."""
    timings = []
    names = ("decode_preprocess","expert_ab","local_global","local_tiles_and_stitch","head_and_policy")
    def checkpoint(log):
        torch.cuda.synchronize()
        log.append(time.perf_counter())
    with ZipFile(archive) as raw:
        for index,row in enumerate(rows):
            member_guard(row)
            t = []
            checkpoint(t)
            with Image.open(BytesIO(raw.read(row["image"]))) as source:
                rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
            native_shape = rgb.shape[:2]
            def reshape(z):
                return resized(z,(512,512))[0].float().cpu().numpy()
            canonical = local.rgb_array(rgb,512)
            x = local.normalize(canonical)[None].cuda()
            tiles = local.tiles_from_rgb(rgb)[None].cuda()
            checkpoint(t)
            with torch.autocast("cuda",dtype=torch.float16):
                a,b = [reshape(model(pixel_values=x).logits) for model in experts]
                checkpoint(t)
                g = reshape(local_net(pixel_values=x).logits)
                checkpoint(t)
                tiled = reshape(local_net(pixel_values=tiles).logits)
            checkpoint(t)
            m = error.evidence(a,b,g,tiled)
            raw_z,_ = head_forward(head,"H4",canonical,m)
            z,_ = score_candidates("R20",m,raw_z,calibrator,tau)
            prediction = resized(torch.from_numpy(z)[None,None],native_shape)[0].sigmoid()>=.5
            require(prediction.shape==native_shape,"Latency replay shape differs")
            checkpoint(t)
            if index>=2:
                timings.append(np.diff(t)*1000.)
    data=np.array(timings)
    return dict(unit="wall-clock ms, batch 1, two warm-up images, native archive to final mask",
                median_ms=float(np.median(data.sum(1))),p90_ms=float(np.quantile(data.sum(1),.9)),
                components_ms=dict(zip(names,np.median(data,axis=0).tolist(),strict=True)),samples=len(data))
