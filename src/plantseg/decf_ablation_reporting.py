"""Validation-only diagnostic and comparison reports for the G13 queue."""
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

from . import g11_complementarity as g11, g11f_runner as f6, jrc_choquet as jrc
from .g4_data import MEAN, STD
from .g4_metrics import counts, loss_parts, scores
from .g4_train import resized
from .g7_boundary_report import paired_ci, table
from .g7_boundary_stats import boundary
from .g7_crps import require
from .g11f_report import groups, QUALITY

G4, ROOT = f6.G4, f6.ROOT
METRICS = ("dice","iou","bf1_2px")
GAPS = ("loss_gap","dice_gap","iou_gap")
POLICIES = ("constrained","unconstrained")


def write_csv(path,rows,fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    G4.atomic(path,lambda dest:G4.output_csv(dest,rows,fields or ("status",)))


def div(n,d):
    return n/d if d else None


def correction_rows(key,grid,truth,baseline,pred,hard):
    a,b = hard
    ref = baseline == truth
    current = pred == truth
    for label in (0,1):
        masks = {"both_correct":(a==truth)&(b==truth),"A_only":(a==truth)&(b!=truth),
                 "B_only":(a!=truth)&(b==truth),"both_wrong":(a!=truth)&(b!=truth)}
        for state,mask in masks.items():
            region = mask & (truth==label)
            fixed = int((region & ~ref & current).sum())
            added = int((region & ref & ~current).sum())
            e1_correct = int((region & ref).sum())
            yield dict(key=key,grid=grid,label=label,state=state,pixels=int(region.sum()),
                       e1_correct=e1_correct,fixed=fixed,new_errors=added,net_fixed=fixed-added,
                       preserved=e1_correct-added)


@torch.inference_mode()
def analyze(code,model,val,config,references):
    native_ids, native_paths, expected = references
    indices = {key:i for i,key in enumerate(native_ids)}
    arrays = [np.load(native_paths[k],mmap_mode="r",allow_pickle=False) for k in ("A","B")] if code == "C7" else []
    model.eval()
    rows, transitions, risks, capacities, recoveries, latency = [],[],[],[],[],[]
    examples = {}
    loss = torch.zeros((),device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for x,y,(native,),(key,) in G4.loader(val,1,42):
        require(key in expected and key.startswith("val/"),"TEST_LOCKED evaluation image")
        x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        with torch.autocast("cuda",dtype=torch.float16):
            result = model(pixel_values=x)
        end.record()
        p = x[:,3:].sigmoid()
        truth = native.astype(bool)
        logits = result.logits[:,0]
        pred = (resized(result.logits,truth.shape)[0].sigmoid()>=.5).cpu().numpy()
        c = counts(pred,native,True)
        n,labels = cv2.connectedComponents(truth.astype(np.uint8),connectivity=8)
        gt = y[0].bool().cpu().numpy()
        canonical = result.probability[0].cpu().numpy()
        hard_pred = canonical >= .5
        far = ~boundary(gt,2)
        info = dict(key=key,lesion_fraction=float(truth.mean()))
        row = dict(**info,**c,**scores(c),components=n-1,
                   missed=int((np.bincount(labels[pred],minlength=n)[1:]==0).sum()),
                   fp_high_far=int((~gt & far & (canonical>=.9)).sum()),
                   fn_high_far=int((gt & far & (canonical<=.1)).sum()))
        rows.append(row)
        loss += loss_parts(logits,y)[0].sum()
        reference_votes = {tag:f6.vote(x[:,3:], members) for tag,members in f6.VOTES.items()
                           if tag=="E1" or (code!="C7" and tag=="E3")}
        for ref,z in reference_votes.items():
            native_ref = (resized(z[:,None],truth.shape)[0].sigmoid()>=.5).cpu().numpy()
            canonical_ref = (z[0].sigmoid()>=.5).cpu().numpy()
            for grid,rb,rr,yy in (("native",native_ref,pred,truth),("canonical",canonical_ref,hard_pred,gt)):
                transitions.append(dict(**info,reference=ref,grid=grid,**g11.changed_errors(rb,rr,yy)))
            if ref == "E1":
                delta = row["dice"]-scores(counts(native_ref,truth))["dice"]
                for category,value in (("gain",delta),("regression",-delta),("lowest_dice",-row["dice"])):
                    if category not in examples or value>examples[category][0]:
                        rgb=(x[0,:3].cpu()*STD+MEAN).clamp(0,1).permute(1,2,0).numpy()
                        examples[category]=(value,key,row["dice"],delta,rgb,gt,canonical_ref,hard_pred)
        if code == "C7":
            hard = (p[0]>=.5).cpu().numpy()
            original = [(resized(torch.from_numpy(np.array(a[indices[key]],copy=True))[None,None].cuda(),
                         truth.shape)[0].sigmoid()>=.5).cpu().numpy() for a in arrays]
            # E1 stays on the original locked fusion-then-resize protocol.
            e1_z = reference_votes["E1"]
            e1_native = (resized(e1_z[:,None],truth.shape)[0].sigmoid()>=.5).cpu().numpy()
            e1_canonical = (e1_z[0].sigmoid()>=.5).cpu().numpy()
            recoveries.extend(correction_rows(key,"canonical",gt,e1_canonical,hard_pred,hard))
            recoveries.extend(correction_rows(key,"native",truth,e1_native,pred,original))
            for code_ref,base in zip(("E0-B","E0-A"),original,strict=True):
                transitions.append(dict(**info,reference=code_ref,grid="native",**g11.changed_errors(base,pred,truth)))
            for code_ref,base in zip(("E0-B","E0-A"),hard,strict=True):
                transitions.append(dict(**info,reference=code_ref,grid="canonical",**g11.changed_errors(base,hard_pred,gt)))
            d = result.disagreement
            row.update(dcr_pixels=int(d.sum()),jer_pixels=int((~d).sum()),
                       dcr_abs_sum=float((result.dcr.abs()*d).sum()),
                       jer_abs_sum=float((result.jer.abs()*(~d)).sum()))
        if result.region_capacity is not None:
            mu = result.region_capacity
            shapley, interactions = jrc.indices(mu)
            # Static capacity has one region. Dynamic summaries use the 16x16 tile grid.
            named = {**{k:mu[:,i] for i,k in enumerate(jrc.CAPACITY_ORDER) if 0<i<7},
                     **{f"shapley_{k}":shapley[:,i] for i,k in enumerate("ABC")}}
            if code != "F6-A4":
                for i,tag in enumerate(("AB","AC","BC")):
                    named[f"interaction_{tag}"] = interactions[:,i]
            if code in ("F6-A1","F6-A2"):
                named["mobius_ABC"] = interactions[:,3]
            hard = p>=.5
            internal_disagreement = hard.any(1)&~hard.all(1)
            pair_context = {"disagreement":internal_disagreement,"agreement":~internal_disagreement,
                            "A_B_disagree":hard[:,0]!=hard[:,1],"A_C_disagree":hard[:,0]!=hard[:,2],
                            "B_C_agree":hard[:,1]==hard[:,2],
                            "near_gt_boundary":torch.from_numpy(~far)[None].to(mu.device)}
            weights = {k:torch.nn.functional.adaptive_avg_pool2d(v.float()[:,None],mu.shape[-2:])[:,0]
                       for k,v in pair_context.items()}
            for tag,value in named.items():
                for context,w in {"all":torch.ones_like(value),**weights}.items():
                    mass=float(w.sum())
                    if mass:
                        avg=float((value*w).sum()/mass)
                        capacities.append(dict(**info,measure=tag,context=context,mean=avg,
                            mean_abs=float((value.abs()*w).sum()/mass),std=float((((value-avg).square()*w).sum()/mass).sqrt())))
        if result.log_risk is not None:
            emp, valid = jrc.joint_target(p,y)
            q = result.log_risk.exp()
            risks.append(dict(**info,kl=float(jrc.risk_loss(result.log_risk,emp,valid)),
                  brier=float((q-emp).square().sum(1)[valid].mean()),
                  joint_error_pred=float((q[:,0]+q[:,8])[valid].mean()),
                  joint_error_observed=float((emp[:,0]+emp[:,8])[valid].mean())))
        latency.append(start.elapsed_time(end))
    require(len(rows)==749 and {r["key"] for r in rows}==expected,"Evaluation replay Validation IDs mismatch")
    return (rows,transitions,recoveries,risks,capacities,examples,dict(validation_loss=float(loss/len(rows)),
             incremental_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
             cache_fusion_median_ms=float(np.median(latency[5:]))))


def save_figures(dest,history,result,examples):
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,4,figsize=(17,8),layout="constrained")
    tracks = (("Loss",("train_monitor_loss","validation_loss")),("Dice",("train_monitor_f1","validation_f1")),
              ("IoU",("train_monitor_iou","validation_iou")),("Loss Gap",("loss_gap",)),
              ("Dice Gap",("f1_gap",)),("IoU Gap",("iou_gap",)),
              ("Loss huấn luyện",("optimization_loss","training_segmentation","training_risk",
                                  "training_recovery","training_preservation")),("Learning rate",("lr",)))
    for ax,(title,keys) in zip(axes.flat,tracks,strict=True):
        for key in keys:
            if history[0].get(key) is not None:
                ax.plot([r["epoch"] for r in history],[r[key] for r in history],label=key)
        if title in ("Loss Gap","Dice Gap"):
            ax.axhline(.1,color="firebrick",linestyle="--")
        for tag,color in (("constrained","gray"),("unconstrained","orange")):
            if epoch:=result[tag].get("epoch"):
                ax.axvline(epoch,color=color,linestyle=":",label=tag)
        ax.set(title=title,xlabel="Epoch")
        ax.legend(fontsize=7)
    fig.savefig(dest/"training_curves.png",dpi=145)
    plt.close(fig)
    if not examples:
        return
    fig,axes=plt.subplots(len(examples),4,figsize=(12,3*len(examples)),squeeze=False,layout="constrained")
    for (category,(_,key,dice,delta,*images)),line in zip(examples.items(),axes,strict=True):
        for ax,im,name in zip(line,images,("Ảnh RGB","GT","E1","Dự đoán"),strict=True):
            ax.imshow(im,cmap="gray",vmin=0,vmax=1)
            ax.set_title(name)
            ax.set_axis_off()
        line[0].set_title(f"{category} · Dice {dice:.3f} · Δ {delta:+.3f}\n{key[4:]}",fontsize=8)
    fig.savefig(dest/"qualitative_masks.png",dpi=135)
    plt.close(fig)


def finish(code,model,val,config,path,report,identity,state,proof,references):
    history = state["history"]
    torch.cuda.synchronize()
    best, eligible = G4.selected_epochs(history)
    results, staged, gallery = {},{},{}
    for policy,epoch,filename in (("constrained",eligible,"best_gap_constrained.pt"),
                                  ("unconstrained",best,"best_val_dice.pt")):
        if not epoch:
            results[policy] = dict(state="NO_ELIGIBLE_CHECKPOINT",epoch=None)
            continue
        checkpoint = torch.load(path/filename,map_location="cpu",weights_only=True)
        require(checkpoint["identity"]==identity and checkpoint["epoch"]==epoch,"Checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"], strict=True)
        if epoch not in staged:
            staged[epoch] = analyze(code,model,val,config,references)
        images, transitions, recovery, risks, capacities, samples, resources = staged[epoch]
        if not gallery:
            gallery=samples
        subgroups = groups(images)
        m = next(r for r in subgroups if r["group"]=="all")
        h = history[epoch-1]
        require(abs(m["dice"]-h["validation_f1"])<1e-6 and abs(m["iou"]-h["validation_iou"])<1e-6
                and abs(resources["validation_loss"]-h["validation_loss"])<1e-5,"Evaluation replay mismatch")
        image_file=f"{policy}_validation_per_image.csv"
        write_csv(path/image_file,images)
        for stem,items in (("subgroups",subgroups),("error_transitions",transitions),
                           ("joint_error_recovery",recovery),("risk",risks),("capacity",capacities)):
            if items:
                write_csv(report/f"{policy}_{stem}.csv",items)
        n_expert = 2 if code=="C7" else 3
        base = next(r for r in G4.rows(g11.OUT/"comparison.csv") if r["model"]==("E1" if code=="C7" else "E3"))
        expert_ms = float(base["sequential_forward_median_ms"])-float(base["fusion_cache_median_ms"])
        risk_summary = {f"risk_{k}":float(np.mean([r[k] for r in risks])) for k in
                        ("kl","brier","joint_error_pred","joint_error_observed")} if risks else {}
        results[policy] = dict(state="ELIGIBLE" if policy=="constrained" else "BEST_VAL",epoch=epoch,**m,
            loss_gap=h["loss_gap"],dice_gap=h["f1_gap"],iou_gap=h["iou_gap"],
            monitor_loss=h["train_monitor_loss"],monitor_dice=h["train_monitor_f1"],monitor_iou=h["train_monitor_iou"],
            checkpoint=filename,checkpoint_sha256=G4.digest(path/filename),per_image_path=image_file,
            per_image_sha256=G4.digest(path/image_file),**resources,**risk_summary,expert_forwards=n_expert,
            trainable_parameters=proof["trainable_parameters"],
            parameters=int(base["parameters"])+proof["trainable_parameters"],
            estimated_total_median_ms=expert_ms+resources["cache_fusion_median_ms"],
            fusion_macs=proof["counted_macs"],expert_peak_allocated_mib=float(base["model_peak_allocated_mib"]))
    proof = dict(identity=identity,model=code,checkpoints=results,training_seconds=sum(r["duration_s"] for r in history),
                 epochs=len(history),stop_reason=state["stop_reason"],peak_training_mib=state["peak_mib"],test_locked=True)
    save_figures(report/"figures",history,results,gallery)
    G4.save_json(path/"evaluation_summary.json",proof)
    G4.heartbeat(path,"COMPLETED","report_ready",epoch=len(history),test_locked=True)


JRC_VARIANTS = {
    "F6-A1": (False,True,True,True), "F6-A2": (False,False,True,True),
    "F6-A3": (True,True,True,False), "F6-A4": (True,True,False,False),
    "F6": (True,True,True,True),
}


def perform_bootstrap(run,reference,model,policy,group=None):
    left = {r["key"]:r for r in run if group is None or float(r["lesion_fraction"])<group}
    right = {r["key"]:r for r in reference}
    require(len(run)==len(reference)==749 and len(right)==749 and left.keys()<=right.keys(),"Evaluation replay pairing failed")
    for metric in METRICS:
        delta = np.array([float(r[metric])-float(right[k][metric]) for k,r in left.items()])
        lo,hi = paired_ci(delta)
        yield dict(policy=policy,comparison=model,group="all" if group is None else f"under{group*100:g}",
                   metric=metric,n=len(delta),delta=float(delta.mean()),ci_low=lo,ci_high=hi,includes_zero=lo<=0<=hi)


def csv_table(rows, columns):
    return table(list(columns),[[r.get(k) for k in columns] for r in rows])


def plot_combined(dest,baseline,diagnostic,ablation,small,cost,transitions,interactions):
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,1,figsize=(13,10),layout="constrained")
    available=[r for r in baseline if r.get("dice") not in (None,"")]
    for ax,metric in zip(axes,METRICS,strict=True):
        ax.bar([r["model"] for r in available],[100*float(r[metric]) for r in available],color="#2F725E")
        ax.set(ylabel="%",title=metric)
    fig.savefig(dest/"baseline_comparison.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,items,title in ((axes[0,0],ablation,"JRC-Choquet"),(axes[0,1],
            [r for r in diagnostic if r["model"] in ("E1","C7")],"DECF và E1")):
        ok=[r for r in items if r.get("dice") not in (None,"")]
        x=np.arange(len(ok))
        for i,k in enumerate(METRICS):
            ax.bar(x+(i-1)*.24,[100*float(r[k]) for r in ok],.22,label=k)
        ax.set(xticks=x,xticklabels=[r["model"] for r in ok],ylabel="%",title=title)
        ax.legend(fontsize=8)
    for k in ("under1","under5"):
        ok=[r for r in small if r["policy"]=="constrained" and r["group"]==k]
        axes[1,0].scatter([r["model"] for r in ok],[100*float(r["dice"]) for r in ok],label=k)
    axes[1,0].set(title="Tổn thương nhỏ",ylabel="Dice (%)")
    axes[1,0].legend(fontsize=8)
    for r in cost:
        if r.get("estimated_total_median_ms") not in (None,"") and r.get("dice") not in (None,""):
            point=(float(r["estimated_total_median_ms"]),100*float(r["dice"]))
            axes[1,1].scatter(*point,label=r["model"])
    axes[1,1].set(title="Chi phí suy luận và Dice",xlabel="ms/ảnh",ylabel="Dice (%)")
    axes[1,1].legend(fontsize=7,ncols=2)
    fig.savefig(dest/"ablation_and_efficiency.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
    rows=[r for r in transitions if r["grid"]=="canonical" and r["state"]=="both_wrong"]
    if rows:
        x=np.arange(len(rows))
        axes[0].bar(x-.18,[r["fixed"] for r in rows],.34,label="Đã sửa")
        axes[0].bar(x+.18,[r["new_errors"] for r in rows],.34,label="Lỗi mới")
        axes[0].set(xticks=x,xticklabels=["Nền" if r["label"]==0 else "Tổn thương" for r in rows],
                    title="DECF tại pixel cả hai chuyên gia sai",ylabel="Số pixel")
        axes[0].legend()
    rows=[r for r in interactions if r["group"]=="all" and r["context"]=="all"
          and r["measure"] in ("interaction_AB","interaction_AC","interaction_BC","mobius_ABC")]
    for run in dict.fromkeys(r["model"] for r in rows):
        r=[x for x in rows if x["model"]==run]
        axes[1].scatter([x["measure"] for x in r],[x["mean_abs"] for x in r],label=run)
    axes[1].set(title="Độ lớn tuyệt đối của tương tác",ylabel="Trung bình theo ảnh")
    if rows:
        axes[1].legend(fontsize=8)
    fig.savefig(dest/"recovery_and_capacity.png",dpi=150)
    plt.close(fig)


def combined(order,decf,ablation,out):
    from . import g9_g10_pilot as g9
    common = G4.rows(g11.OUT/"comparison.csv")
    votes = {r["model"]:r for r in common}
    historic = {code:[] for code in votes}
    for row in G4.rows(g11.OUT/"replay_per_image.csv"):
        if row["split"]=="val":
            historic[row["model"]].append(row)
    reference = g9.READ(f6.REPORT/"evaluation_summary.json")
    ablation_rows, all_small, stats, interaction_rows = {},[],[],[]
    diagnostics,cost,recovery_summary=[],[],[]
    states = {code:g9.READ(path/"status.json")["state"] for code,path in order.items()}
    report_paths = {code:decf if code=="C7" else ablation/code for code in order}
    analyses = {code:g9.READ(path/"evaluation_summary.json") for code,path in order.items() if states[code]=="COMPLETED"}
    projected = ("model","state","epoch",*QUALITY,*GAPS,"parameters","trainable_parameters","training_seconds")
    decision = "BLOCKED" if "C7" not in analyses else "NO-GO"
    target = strong = guard = False
    for policy in POLICIES:
        full = reference["results"][policy]
        full_images = G4.rows(f6.REPORT/f"{policy}_validation_per_image.csv")
        out_rows = []
        ablation_rows[policy] = out_rows
        for code in (*order,"F6"):
            if code == "F6":
                entry = dict(full,training_seconds=reference["training_seconds"],
                             parameters=reference["total_inference_parameters"],trainable_parameters=reference["trainable"],
                             estimated_total_median_ms=(float(votes["E3"]["sequential_forward_median_ms"])
                                 -float(votes["E3"]["fusion_cache_median_ms"])+full["fusion_median_ms"]))
            else:
                entry = ({**analyses[code]["checkpoints"][policy],"training_seconds":analyses[code]["training_seconds"],
                         "peak_training_mib":analyses[code]["peak_training_mib"]} if code in analyses else {"state":states[code]})
            entry["model"] = code
            if code in JRC_VARIANTS:
                flags=dict(zip(("joint_risk_supervision","dynamic_capacity","pairwise_interaction","third_order_interaction"),
                               JRC_VARIANTS[code],strict=True))
                out_rows.append({**{k:entry.get(k) for k in projected},**flags})
            if policy == "constrained":
                diagnostics.append({k:entry.get(k) for k in projected})
                cost.append(entry)
            if not entry.get("epoch"):
                continue
            if code == "F6":
                by_size = groups([dict(r,**{k:float(r[k]) for k in (*QUALITY,"lesion_fraction")},
                    **{k:int(r[k]) for k in ("tp","fp","fn","tn","missed","components","fp_high_far","fn_high_far")})
                    for r in full_images])
                images = full_images
            else:
                images = G4.rows(order[code]/entry["per_image_path"])
                by_size = G4.rows(report_paths[code]/f"{policy}_subgroups.csv")
            all_small.extend(dict(model=code,policy=policy,**r) for r in by_size)
            references = ("E1","E0-A","E0-B") if code=="C7" else ("E1","E3")
            for rival in references:
                name={"E0-A":"G9-A","E0-B":"G9-B"}.get(rival,rival)
                stats.extend(perform_bootstrap(images,historic[rival],f"{code}-{name}",policy))
            if code in JRC_VARIANTS and code!="F6":
                stats.extend(perform_bootstrap(full_images,images,f"F6-{code}",policy))
            if policy=="constrained" and code == "C7":
                target=entry["dice"]>=.76 and entry["iou"]>=.65 and entry["bf1_2px"]>=.35
                strong=(entry["dice"]>=.7611 and entry["iou"]>float(votes["E1"]["val_iou"])
                        and entry["bf1_2px"]>=max(.35,float(votes["E1"]["val_bf1_2px"])-.01))
                sizes={r["group"]:r for r in by_size}
                guard=float(sizes["under1"]["dice"])>=.4749 and float(sizes["under5"]["dice"])>=.6031 and float(sizes["under5"]["fpr"])<=.0444
                decision=("GO_ABLATION" if target and strong and guard else "BORDERLINE" if target else "NO-GO")
                counts_by_state=defaultdict(Counter)
                for r in G4.rows(decf/"constrained_joint_error_recovery.csv"):
                    counts_by_state[r["grid"],int(r["label"]),r["state"]].update(
                        {k:int(r[k]) for k in ("pixels","e1_correct","fixed","new_errors","net_fixed","preserved")})
                for (grid,label,state),counts_row in counts_by_state.items():
                    recovery_summary.append(dict(grid=grid,label=label,state=state,**counts_row,
                        recovery_rate=div(counts_row["fixed"],counts_row["pixels"]-counts_row["e1_correct"]),
                        preservation_rate=div(counts_row["preserved"],counts_row["e1_correct"])))
                route_rows=G4.rows(order[code]/entry["per_image_path"])
                write_csv(decf/"residual_magnitudes.csv",[dict(route=k,mean_abs=div(sum(float(r[f"{k}_abs_sum"]) for r in route_rows),
                    sum(int(r[f"{k}_pixels"]) for r in route_rows))) for k in ("dcr","jer")])
            if policy=="constrained" and code in JRC_VARIANTS:
                if code=="F6":
                    interaction_rows.extend(dict(model=code,group=r["group"],context="all" if r["context"]=="tile" else r["context"],
                      **{k:r[k] for k in ("measure","mean","mean_abs","n")}) for r in G4.rows(f6.REPORT/"interaction_analysis.csv")
                      if r["policy"]=="constrained")
                else:
                    grouped=defaultdict(list)
                    for r in G4.rows(report_paths[code]/"constrained_capacity.csv"):
                        for tag,(lo,hi) in (("all",(0,1.01)),("under1",(0,.01)),("under5",(0,.05))):
                            if lo<=float(r["lesion_fraction"])<hi:
                                grouped[tag,r["context"],r["measure"]].append(r)
                    for (group,context,key),bins in grouped.items():
                        interaction_rows.append(dict(model=code,group=group,context=context,measure=key,n=len(bins),
                            **{k:float(np.mean([float(r[k]) for r in bins])) for k in ("mean","mean_abs","std")}))
        write_csv(ablation/f"ablation_{'gap_constrained' if policy=='constrained' else 'unconstrained'}.csv",out_rows)
    baseline=[]
    for r in G4.rows(ROOT/"reports/g8_architecture_pilot/comparison_gap_constrained.csv"):
        if r["model"] in ("F0","P1","B01","B02","B03","B04","B05","B06","B07") and r["dice"]:
            baseline.append({**{k:r.get(k) for k in projected},"model":"P0" if r["model"]=="F0" else r["model"],
                             "training_seconds":r["seconds"]})
    for code in ("K1","K2","K3"):
        r=g9.READ(ROOT/f"runs/g7_1_crps/{code}/constrained_validation_summary.json")
        assert r["test_locked"] and r["seed"]==42
        h=r["best_monitor"]
        baseline.append(dict(model=code,state="COMPLETED",epoch=r["best_epoch"],
             **{k:r["validation"]["macro"][k] for k in QUALITY},loss_gap=h["loss_gap"],dice_gap=h["f1_gap"],
             iou_gap=abs(h["train_monitor_iou"]-h["validation_iou"]),parameters=r["parameters"],
             trainable_parameters=r["trainable"],training_seconds=r["training_seconds"]))
    baseline.extend(r for r in diagnostics if r["model"] in ("F6","C7"))
    for r in common:
        model={"E0-A":"G9-A","E0-B":"G9-B","E0-W":"G10-W"}.get(r["model"],r["model"])
        info=dict(model=model,state="FROZEN_REFERENCE",epoch={"G9-A":14,"G9-B":8,"G10-W":13}.get(model),
                  **{k:r.get(f"val_{k}") for k in QUALITY},**{k:r[k] for k in GAPS},parameters=r["parameters"])
        diagnostics.append(info)
        cost.append(dict(**info,estimated_total_median_ms=r["sequential_forward_median_ms"],
                         expert_forwards=r["forward_passes"],expert_peak_allocated_mib=r["model_peak_allocated_mib"],
                         latency_source="G11 measurement"))
    for r in G4.rows(g11.OUT/"subgroup_comparison.csv"):
        if r["split"]=="val" and r["model"] in ("E1","E2","E3"):
            all_small.append(dict(model=r["model"],policy="constrained",**{k:r[k] for k in
                 ("group","n",*QUALITY,"fpr","fnr","missed","components","fp_high_far","fn_high_far")}))
    costs = ("model","parameters","trainable_parameters","training_seconds","expert_forwards","fusion_macs",
             "cache_fusion_median_ms","estimated_total_median_ms","expert_peak_allocated_mib","peak_training_mib","dice","latency_source")
    for r in cost:
        r.setdefault("latency_source","G11 experts + measured fusion" if r.get("estimated_total_median_ms") else None)
    for path,items in ((out/"baseline_comparison.csv",baseline),(out/"jrc_ablation_comparison.csv",ablation_rows["constrained"]),
                       (out/"research_diagnostic_comparison.csv",diagnostics),(out/"small_lesion_comparison.csv",all_small),
                       (ablation/"interaction_analysis.csv",interaction_rows),
                       (ablation/"paired_statistics.csv",[r for r in stats if not r["comparison"].startswith("C7-")]),
                       (decf/"paired_statistics.csv",[r for r in stats if r["comparison"].startswith("C7-")])):
        write_csv(path,items)
    write_csv(out/"computational_cost.csv",[{k:r.get(k) for k in costs} for r in cost])
    if recovery_summary:
        write_csv(decf/"joint_recovery_summary.csv",recovery_summary)
    plot_combined(out/"figures",baseline,diagnostics,ablation_rows["constrained"],all_small,cost,recovery_summary,interaction_rows)
    comparison_columns=("model","state","epoch",*METRICS,*GAPS)
    ablation_columns=(*comparison_columns,"joint_risk_supervision","dynamic_capacity","pairwise_interaction",
                      "third_order_interaction","parameters","trainable_parameters","training_seconds")
    jrc_notes=[]
    f6_dice=reference["results"]["constrained"]["dice"]
    for row in ablation_rows["constrained"]:
        if row["model"]=="F6" or row.get("dice") is None:
            continue
        effect=next(r for r in stats if r["comparison"]=="F6-"+row["model"] and r["policy"]=="constrained" and r["metric"]=="dice")
        verdict="CI chứa 0" if effect["includes_zero"] else "F6 cao hơn" if effect["delta"]>0 else "Ablation cao hơn"
        jrc_notes.append((row["model"],100*(f6_dice-row["dice"]),100*effect["ci_low"],100*effect["ci_high"],verdict))
    jrc_text="\n\n".join(("# JRC-Choquet — Báo cáo ablation",csv_table(ablation_rows["constrained"],ablation_columns),
        "So sánh ghép ảnh F6 trừ ablation, đơn vị điểm phần trăm Dice.",
        table(["Ablation","Δ Dice","CI 95% thấp","CI 95% cao","Diễn giải"],jrc_notes),
        "A1 đồng thời bỏ giám sát, ngữ nghĩa rủi ro và tách gradient. A2 thay cả điều kiện vùng bằng sáu scalar. "
        "A3 và A4 có số tham số hơi khác ở lớp chiếu. Một seed và Validation dùng nhiều vòng giới hạn diễn giải."))
    (ablation/"JRC_ABLATION_FINAL_REPORT.md").write_text(jrc_text+"\n",encoding="utf-8")
    decf_rows=[dict(policy=k,model="C7",**r) for k,r in analyses.get("C7",{}).get("checkpoints",{}).items()]
    decf_text="\n\n".join(("# G13 — DECF Full",f"Kết luận {decision}. Mục tiêu đạt {target}. Tín hiệu mạnh {strong}. Giới hạn lesion nhỏ đạt {guard}.",
        csv_table(decf_rows,("policy",*comparison_columns)),
        "Phân tích lỗi dùng hai lưới riêng. Joint FN recovery là số pixel tổn thương được sửa trong vùng cả hai chuyên gia sai. "
        "Joint FP removal được tính tương tự cho nền. Hai penalty huấn luyện là điều kiện mềm.",
        csv_table(recovery_summary,("grid","label","state","pixels","fixed","new_errors","net_fixed","preservation_rate")),
        "Benchmark giữ nguyên. Toàn bộ số học chỉ trên Validation. Test khóa."))
    (decf/"G13_FINAL_REPORT.md").write_text(decf_text+"\n",encoding="utf-8")
    final="\n\n".join(("# PlantSeg — DECF Full và JRC-Choquet ablation",
        f"DECF {decision}. Seed 42. Test khóa. Trạng thái lần lượt {states}.",
        "## Bảng A — Baseline",csv_table(baseline,comparison_columns),
        "## Bảng B — Ablation JRC-Choquet",csv_table(ablation_rows["constrained"],ablation_columns),
        "## Bảng C — Đối chứng nghiên cứu",csv_table(diagnostics,comparison_columns),
        "## Giới hạn", "So sánh trên Validation, một seed và in-sample stacking. CI bootstrap theo ảnh, 2.000 lần. "
        "Đối chứng F6 dùng checkpoint và per-image artifacts đã xác minh. Không suy ra đóng góp thành phần từ việc vượt các baseline kiến trúc."))
    (out/"FINAL_COMBINED_REPORT.md").write_text(final+"\n",encoding="utf-8")
    return states
