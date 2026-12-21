"""Run the CPU-only G16 audit on frozen two-expert logits."""
from collections import defaultdict
import csv
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from . import g11_complementarity as g11, g11f_runner as f6, g16_regions as region
from . import g14_decf_diagnosis as g14, g14_decf_statistics as stat
from .clean_v1 import load_pair
from .g4_metrics import _erode, counts, loss_parts, scores
from .g4_train import resized
from .g7_crps import inventory, require

G4, ROOT = f6.G4,f6.ROOT
RUN = ROOT/"runs/g16_regional_fusion_feasibility"
OUT = ROOT/"reports/g16_regional_fusion_feasibility"
METHODS = ("E1","local_oracle","overlap_oracle","pixel_oracle")


def inputs():
    dev,archive = inventory(check_archive=True)
    ids = [r["key"] for r in dev]
    monitor_file = g14.g13.g9.MONITOR
    monitor = {r["key"] for r in G4.rows(monitor_file)}
    old = g14.READ(f6.REPORT/"prediction_provenance.json")
    ref = g14.READ(g14.OUT/"provenance.json")
    require(ref["test_locked"] and ref["benchmark"]==G4.EXPECTED_SHA and
            len(monitor)==512 and ref["monitor"]==G4.digest(monitor_file) and
            monitor <= {r["key"] for r in dev if r["split"]=="train"},"Benchmark/monitor provenance differs")
    cache_identity = {k:old[k] for k in ("benchmark","experts","preprocess","logits","torch","test_locked")}
    paths = []
    for code,name,epoch in (("A","G9-B",8),("B","G9-A",14)):
        expert = ref["experts"][code]
        require(expert==old["experts"][code] and (expert["run"],expert["epoch"],expert["weights"])==(name,epoch,"NativeEMA")
            and G4.digest(ROOT/expert["checkpoint"])==expert["checkpoint_sha256"],f"Expert {code} provenance mismatch")
        p = Path(ref["cache"][code]["path"]).resolve()
        require(p in {(f6.CACHE/f"{code}_logits.npy").resolve(),
                      (g14.g13.QUEUE/"recovered_cache"/f"{code}_logits.npy").resolve()},"Unexpected cache path")
        record = g11.cache_fingerprint(p,p.with_name(f"{code}_logits_index.json"),cache_identity,ids)
        require(record is not None and record["shape"]==[5191,512,512] and
                record["sha256"]==ref["cache"][code]["sha256"],f"Cache integrity failed for {code}")
        paths.append(p)
    baseline = next(r for r in G4.rows(g11.OUT/"comparison.csv") if r["model"]=="E1")
    require(G4.digest(g11.OUT/"comparison.csv")==old["g11_comparison_sha256"],"E1 reference changed")
    provenance = dict(benchmark=ref["benchmark"],monitor=ref["monitor"],experts=ref["experts"],cache=ref["cache"],
        e1_reference_sha256=old["g11_comparison_sha256"],device="cpu",grid=[512,512],threshold=.5,connectivity=8,
        test_locked=True,implementation={p.name:G4.digest(p) for p in (Path(__file__),Path(region.__file__),
                           Path(__file__).with_name("g16_regional_report.py"))})
    G4.save_json(OUT/"provenance.json",provenance)
    return dev,archive,paths,monitor,baseline


def image_audit(z,rgb,truth):
    shape = (512,512)
    y = np.asarray(Image.fromarray(truth.astype("uint8")).resize(shape,Image.Resampling.NEAREST),dtype=bool)
    probs = z.sigmoid().numpy()
    a,b = probs>=.5
    e1 = g11.soft_vote(z[:,None])[0]
    base = e1.sigmoid().numpy()>=.5
    labels,a_positive = region.candidates(a,b)
    inside = labels>0
    area,dt,dp = region.deltas(labels,a_positive,y,base)
    delta_correct = 2*dt-dp
    tp,n_pred,n_truth = int((base&y).sum()),int(base.sum()),int(y.sum())
    local = np.argmax(delta_correct,axis=1)
    global_actions,steps = region.oracle_overlap(tp,n_pred,n_truth,dt,dp)
    select = lambda choices: np.r_[0,choices][labels]
    pixel = np.where(inside&(base!=y),np.where(a==y,1,2),0)
    action_maps = (None,select(local),select(global_actions),pixel)
    edge = truth&~_erode(truth,1)
    near = cv2.dilate(edge.astype("uint8"),g11.RADIUS_2).astype(bool)
    gt_n,gt_labels = cv2.connectedComponents(y.astype("uint8"),connectivity=8)
    gt_area = np.bincount(gt_labels.ravel(),minlength=gt_n)[1:]
    gt_covered = np.bincount(gt_labels[inside],minlength=gt_n)[1:]>0
    outside = (~inside)&(base!=y)
    tiny = gt_area<.01*y.size
    coverage = dict(candidate_pixels=int(inside.sum()),pixels=y.size,n_regions=len(area),
        a_only_regions=int(a_positive.sum()),b_only_regions=int((~a_positive).sum()),
        beneficial_regions=int((delta_correct[:,1:].max(1)>0).sum()),
        harmful_only_regions=int((delta_correct[:,1:].max(1)<0).sum()),
        e1_error_pixels=int((base!=y).sum()),outside_fp=int((outside&~y).sum()),outside_fn=int((outside&y).sum()),
        joint_errors=int(((a!=y)&(b!=y)).sum()),joint_errors_inside=int((inside&(a!=y)&(b!=y)).sum()),
        error_a=int((a!=y).sum()),error_b=int((b!=y).sum()),union_errors=int(((a!=y)|(b!=y)).sum()),
        e1_fp=int((base&~y).sum()),e1_fn=int((~base&y).sum()),foreground_pixels=n_truth,
        components=gt_n-1,covered_components=int(gt_covered.sum()),tiny_components=int(tiny.sum()),
        covered_tiny_components=int((gt_covered&tiny).sum()),global_iterations=steps,
        local_action_regions=int(np.count_nonzero(local)),overlap_action_regions=int(np.count_nonzero(global_actions)))
    result = []
    for name,action in zip(METHODS,action_maps,strict=True):
        logits = e1 if action is None else torch.where(torch.from_numpy(action==1),z[0],
                    torch.where(torch.from_numpy(action==2),z[1],e1))
        pred = logits.sigmoid().numpy()>=.5
        if name in ("local_oracle","overlap_oracle"):
            action_by_region = local if name=="local_oracle" else global_actions
            ix = np.arange(len(area))
            require(tp+int(dt[ix,action_by_region].sum())==int((pred&y).sum()) and
                    n_pred+int(dp[ix,action_by_region].sum())==int(pred.sum()),"Canonical counts disagree with selected actions")
        native = (resized(logits[None,None],truth.shape)[0].sigmoid()>=.5).numpy()
        c = scores(counts(pred,y))
        n = scores(g11.boundary_counts(native,truth,edge,near))
        losses = loss_parts(logits[None],torch.from_numpy(y)[None])
        fixed,added = (base!=y)&(pred==y),(base==y)&(pred!=y)
        result.append(dict(method=name,canonical_dice=c["dice"],canonical_iou=c["iou"],
            **{f"native_{k}":n[k] for k in ("dice","iou","bf1_2px","precision","recall")},
            loss=float(losses[0][0]),fixed_fp=int((fixed&~y).sum()),fixed_fn=int((fixed&y).sum()),
            new_fp=int((added&~y).sum()),new_fn=int((added&y).sum())))
    require(result[2]["canonical_dice"]+1e-12>=result[1]["canonical_dice"] and
            result[3]["canonical_dice"]+1e-12>=result[2]["canonical_dice"],"Oracle ordering differs")
    rgb512 = np.asarray(Image.fromarray(rgb).resize(shape,Image.Resampling.BILINEAR))
    features = region.descriptors(rgb512,labels,probs,area)
    return result,coverage,features,delta_correct,local,global_actions,a_positive


@torch.inference_mode()
def audit(dev, archive,paths,monitor,baseline):
    from .g16_regional_report import replay
    cached = [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
    results, coverage = [],[]
    histogram = defaultdict(lambda:np.zeros((2,128),dtype="int64"))
    region_output = OUT/"G16_REGION_RECORDS.csv"
    with ZipFile(archive) as raw, region_output.with_suffix(".csv.tmp").open("w",encoding="utf-8",newline="") as handle:
        writer = None
        # Check Validation first, then Train-Monitor, before the remaining Train.
        order = sorted(range(len(dev)),key=lambda i: (0 if dev[i]["split"]=="val" else 1 if dev[i]["key"] in monitor else 2,i))
        for step,index in enumerate(order,1):
            row = dev[index]
            key = row["key"]
            require(row["split"] in ("train","val"),"TEST_LOCKED")
            split = "val" if row["split"]=="val" else "monitor" if key in monitor else "train_other"
            rgb,truth = load_pair(raw,row)
            truth = truth.astype(bool)
            maps = torch.from_numpy(np.stack([x[index] for x in cached]))
            scores_data,c,features,correct,local,overlap,direction = image_audit(maps,rgb,truth)
            fraction = float(truth.mean())
            meta = dict(key=key,split=split,lesion_fraction=fraction,band=stat.band(fraction))
            results.extend(dict(**meta,**r) for r in scores_data)
            coverage.append(dict(**meta,**c))
            if features:
                if writer is None:
                    writer = csv.writer(handle)
                    writer.writerow(("key","split","region","direction",*features,"gain_correct_a","gain_correct_b","local_action","overlap_action"))
                writer.writerows((key,split,i+1,"A" if direction[i] else "B",*(f"{v[i]:.8g}" for v in features.values()),
                                  int(correct[i,1]),int(correct[i,2]),int(local[i]),int(overlap[i])) for i in range(len(local)))
                for desc, values in features.items():
                    scale = np.log1p(values)/np.log1p((4 if desc=="perimeter" else 1)*512**2) if desc in ("area","perimeter") else values
                    ix = np.clip((scale*128).astype("int32"),0,127)
                    for j,action in enumerate(("A","B"),1):
                        for k,sel in enumerate((correct[:,j]<0,correct[:,j]>0)):
                            histogram[split,action,desc][k] += np.bincount(ix[sel],minlength=128)
            if step==1 or step%100==0 or step==len(order):
                G4.heartbeat(RUN,"RUNNING","regional_audit",processed=step,total=len(order),split=split,test_locked=True)
                G4.log(f"G16 CPU regional audit {step}/{len(order)} ({split})")
            if step==1261:
                checks = replay(results,baseline)
                G4.save_json(OUT/"e1_replay_preflight.json",checks)
                G4.log(f"E1 replay passed, max delta {max(r['error'] for r in checks):.9g}")
        handle.flush()
    region_output.with_suffix(".csv.tmp").replace(region_output)
    return results,coverage,histogram


def main():
    from .g16_regional_report import export
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with G4.process_lock(RUN/"run.lock"):
        if g14.READ(RUN/"status.json",{}).get("state")=="COMPLETED":
            return
        try:
            started = time.perf_counter()
            cv2.setNumThreads(2)
            torch.set_num_threads(2)
            G4.heartbeat(RUN,"RUNNING","verify_provenance",test_locked=True)
            dev,archive,paths,monitor,baseline = inputs()
            G4.log("G16 verified benchmark, two expert caches, EMA and monitor provenance")
            results,coverage,hist = audit(dev,archive,paths,monitor,baseline)
            G4.heartbeat(RUN,"RUNNING","reporting",test_locked=True)
            export(OUT,results,coverage,hist,baseline,started)
            G4.heartbeat(RUN,"COMPLETED","report_ready",test_locked=True)
        except Exception as error:
            G4.heartbeat(RUN,"FAILED","audit_error",reason=str(error),test_locked=True)
            raise


if __name__=="__main__":
    main()
