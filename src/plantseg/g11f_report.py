"""F6 completion reports on the frozen Validation split."""
from collections import defaultdict
import math
import time

import cv2
import numpy as np
import torch

from . import g11f_runner as f6, g11_complementarity as g11, jrc_choquet as jrc
from .g4_metrics import counts, loss_parts, scores
from .g4_train import resized
from .g7_boundary_report import csv_out, paired_ci, table
from .g7_boundary_stats import boundary

G4, REPORT, ROOT = f6.G4, f6.REPORT, f6.ROOT
QUALITY = ("dice","iou","miou","bf1_2px","precision","recall")
SMALL = {"under1": (0,.01), "1_to_5": (.01,.05), "5_to_10": (.05,.1),
         "atleast10": (.1,1.01), "under5": (0,.05), "all": (0,1.01)}
INTERACTIONS = ("shapley_A","shapley_B","shapley_C","interaction_AB","interaction_AC",
                "interaction_BC","mobius_ABC")
NON_ADDITIVE = ("mobius_AB", "mobius_AC", "mobius_BC", "mobius_ABC")


def preflight(proof, caches, replays):
    reports = {
        "G11F_CACHE_REPORT.md": ["# Cache chuyên gia F6",
              table(["Chuyên gia","ID","Đã có trong G11","Train suy luận lần đầu","SHA-256"],
                    [(n,len(r["keys"]),r["g11_reused"],r["inferred_train"],r["sha256"]) for n,r in caches.items()]),
              "Logit FP32 đã chuẩn hóa trên lưới 512. Chuyên gia nạp trọng số EMA và đóng băng hoàn toàn.",
              table(["Tổ hợp","Sai lệch tuyệt đối lớn nhất khi đối chiếu G11"],
                    [(r["model"],r["max_absolute_replay_delta"]) for r in replays])],
        "G11F_SMOKE_REPORT.md": ["# Kiểm thử CUDA F6", table(["Kiểm tra","Giá trị"],list(proof.items()))],
        "G11F_ARCHITECTURE.md": ["# Kiến trúc F6",
              "Đầu vào 17 kênh, gồm RGB, xác suất, logit, entropy, bất đồng từng cặp, trung bình và biên độ.",
              "Encoder Conv–GroupNorm–SiLU, residual depthwise và các mức 32/64/96 kênh. "
              "Lưới đặc trưng là 128², 64² và 32², gộp đa tỷ lệ về 16². "
              "Trường nhận cục bộ lý thuyết tối đa 152 × 152 pixel ở tâm tile của nhánh sâu và đầu risk, "
              "chưa tính tác động thống kê toàn ảnh của GroupNorm.",
              "Đầu risk xuất 16 log-xác suất. Đầu capacity nhận 36 kênh gồm 16 xác suất và 20 mô tả rủi ro, "
              "qua 32 kênh ẩn và sáu logit đầu ra. Chỉ train hai đầu và encoder nhẹ.",
              f"Số tham số học {proof['parameters']:,}. Đỉnh cấp phát CUDA khi smoke {proof['peak_allocated_mib']:.0f} MiB."]
    }
    for name,lines in reports.items():
        (REPORT/name).write_text("\n\n".join(lines)+"\n",encoding="utf-8")


def mean(items,key):
    return float(np.mean([r[key] for r in items]))


def groups(rows):
    output=[]
    for name,(low,high) in SMALL.items():
        selected=[r for r in rows if low<=r["lesion_fraction"]<high]
        if not selected:
            continue
        tp,fp,fn,tn=(sum(r[k] for r in selected) for k in ("tp","fp","fn","tn"))
        output.append(dict(group=name,n=len(selected),**{k:mean(selected,k) for k in QUALITY},
                           fpr=fp/(fp+tn) if fp+tn else None,fnr=fn/(fn+tp) if fn+tp else None,
                           missed=sum(r["missed"] for r in selected), components=sum(r["components"] for r in selected),
                           fp_high_far=sum(r["fp_high_far"] for r in selected),
                           fn_high_far=sum(r["fn_high_far"] for r in selected)))
    return output


def moments(values):
    return {"mean":float(np.mean(values)),"abs_mean":float(np.mean(np.abs(values))),
            "std":float(np.std(values)),"q10":float(np.quantile(values,.1)),
            "q50":float(np.quantile(values,.5)),"q90":float(np.quantile(values,.9))}


@torch.inference_mode()
def checkpoint_analysis(model,val,config,policy):
    images,risks,capacities,transitions=[],[],[],[]
    reliability=defaultdict(list)
    risk_sums=torch.zeros((16,2),device="cuda",dtype=torch.float64)
    conditional_entropy=0.
    n_tiles=0
    timings=[]
    total=torch.zeros(3,device="cuda")
    metric_peak=0
    exemplars={}
    model.eval()
    for x,y,(native,),(key,) in G4.loader(val,1,42):
        require_val=key.startswith("val/") and val.records[0]["split"]=="val"
        f6.require(require_val,"TEST_LOCKED checkpoint analysis")
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        with torch.autocast("cuda",dtype=torch.float16):
            result=model(pixel_values=x)
        end.record()
        truth=native.astype(bool)
        near=boundary(y[0].cpu().numpy().astype(bool),2)
        gt=y[0].bool()
        logit=result.logits[:,0]
        prediction=(resized(result.logits,truth.shape)[0].sigmoid()>=.5).cpu().numpy()
        native_counts=counts(prediction,native,True)
        n,labels=cv2.connectedComponents(truth.astype(np.uint8),connectivity=8)
        misses=int((np.bincount(labels[prediction],minlength=n)[1:]==0).sum())
        canonical=result.probability[0]
        error=(canonical>=.5)!=gt
        far=torch.from_numpy(~near).to(gt.device)
        image=dict(key=key,lesion_fraction=float(truth.mean()),**native_counts,**scores(native_counts),
                   components=n-1,missed=misses,
                   fp_high_far=int((error & ~gt & far & (canonical>=.9)).sum()),
                   fn_high_far=int((error & gt & far & (canonical<=.1)).sum()))
        images.append(image)
        total+=torch.stack([p.sum() for p in loss_parts(logit,y)])
        p=x[:,3:].sigmoid()
        truths=y.bool()
        correctness=((p>=.5)==truths[:,None]).sum(1)[0]
        agree=(p[0]>=.5).all(0)|(p[0]<.5).all(0)
        consensus_margin = (p[0]-.5).abs().amin(0)
        flip = agree & ((canonical>=.5)!=(p[0,0]>=.5))
        f6.require(not bool((flip & (consensus_margin>4*torch.finfo(p.dtype).eps)).any()),
                   "Canonical Choquet consensus bound violated")
        stats={"key":key,"lesion_fraction":image["lesion_fraction"],
               "consensus_fp32_threshold_ties":int(flip.sum())}
        for count in range(4):
            state=correctness==count
            stats[f"pixels_{count}_right"]=int(state.sum())
            stats[f"f6_wrong_{count}_right"]=int((state&error).sum())
        q_target,valid=jrc.joint_target(p,y)
        estimated=result.log_risk.exp()
        empirical=q_target.permute(0,2,3,1)[valid]
        risk_sums[:,0]+=empirical.sum(0)
        risk_sums[:,1]+=empirical.square().sum(0)
        conditional_entropy+=float(-torch.special.xlogy(empirical,empirical).sum())
        count_tiles=len(empirical)
        n_tiles+=count_tiles
        risks.append(dict(**stats,valid_tiles=count_tiles,kl=float(jrc.risk_loss(result.log_risk,q_target,valid)),
                          ce=float(-(q_target*result.log_risk).sum(1)[valid].mean()),
                          brier=float((estimated-q_target).square().sum(1)[valid].mean())))
        counts_risk=risks[-1]
        for cls in (0,1):
            class_hat=estimated[:,8*cls:8*(cls+1)].sum(1)[valid]
            class_true=q_target[:,8*cls:8*(cls+1)].sum(1)[valid]
            joint_hat=estimated[:,8*cls][valid]
            joint_true=q_target[:,8*cls][valid]
            fit=class_true>0
            conditional_hat=joint_hat[fit]/class_hat[fit].clamp_min(1e-12)
            conditional_true=joint_true[fit]/class_true[fit]
            weight=class_true[fit]
            brier=((conditional_hat-conditional_true).square()*weight).sum()/weight.sum().clamp_min(1e-12)
            counts_risk.update({f"class{cls}_prevalence_pred":float(class_hat.mean()),
                  f"class{cls}_prevalence_obs":float(class_true.mean()),
                  f"class{cls}_joint_error_pred":float(joint_hat.mean()),
                  f"class{cls}_joint_error_obs":float(joint_true.mean()),
                  f"class{cls}_conditional_joint_brier":float(brier) if bool(fit.any()) else None})
        reliability_bin=(estimated[:,0]+estimated[:,8])[valid].cpu().numpy()
        observed=(q_target[:,0]+q_target[:,8])[valid].cpu().numpy()
        for prob,obs in zip(reliability_bin,observed,strict=True):
            reliability[min(9,int(prob*10))].append((float(prob),float(obs)))
        # Tile statistics and contextual means at the evaluation grid.
        raw=result.raw_capacity
        tile=jrc.capacity(raw)
        shapley,interaction=jrc.indices(tile)
        pair_terms=jrc.mobius(tile)[:,[2,4,5]]
        series=torch.cat((tile[:,1:7],shapley,interaction,pair_terms),dim=1)[0].flatten(1).cpu().numpy()
        names=(*jrc.CAPACITY_ORDER[1:7],*INTERACTIONS,*NON_ADDITIVE[:3])
        for name,vals in zip(names,series,strict=True):
            capacities.append(dict(key=key,policy=policy,context="tile",measure=name,
                                   lesion_fraction=image["lesion_fraction"],**moments(vals)))
        mu=jrc.capacity(torch.nn.functional.interpolate(raw, (512,512),mode="bilinear",align_corners=False))
        sh,ix=jrc.indices(mu)
        values=torch.cat((sh,ix),dim=1)[0]
        for context,mask in (("disagreement",~agree),("agreement",agree),("near_gt_boundary",~far),
                             ("far_gt_boundary",far)):
            if bool(mask.any()):
                chosen=values[:,mask]
                stats2=torch.stack((chosen.mean(1),chosen.abs().mean(1),chosen.std(1,correction=0)),dim=1).cpu().tolist()
                for name,(value,absolute,std) in zip(INTERACTIONS,stats2,strict=True):
                    capacities.append(dict(key=key,policy=policy,context=context,measure=name,
                                      lesion_fraction=image["lesion_fraction"],mean=value,abs_mean=absolute,
                                      std=std,q10=None,q50=None,q90=None))
        for code in ("E1","E3"):
            prior=f6.vote(x[:,3:],f6.VOTES[code])
            old_canonical=prior[0].sigmoid()>=.5
            old=(resized(prior[:,None],truth.shape)[0].sigmoid()>=.5).cpu().numpy()
            native_diff=g11.changed_errors(old,prediction,truth)
            canonical_diff=g11.changed_errors(old_canonical.cpu().numpy(),
                                              (canonical>=.5).cpu().numpy(),gt.cpu().numpy())
            for system,change in (("native",native_diff),("canonical",canonical_diff)):
                transitions.append(dict(key=key,policy=policy,reference=code,grid=system,
                                        lesion_fraction=image["lesion_fraction"],**change))
            if code=="E1":
                delta=image["dice"]-scores(counts(old,native))["dice"]
                for tag,better in (("gain",1),("decline",-1)):
                    if tag not in exemplars or better*delta>better*exemplars[tag][0]:
                        from .g4_data import MEAN, STD
                        rgb=(x[0,:3].cpu()*STD+MEAN).clamp(0,1).permute(1,2,0).numpy()
                        exemplars[tag]=(delta,key,rgb,gt.cpu().numpy(),old_canonical.cpu().numpy(),
                                        (canonical>=.5).cpu().numpy())
        timings.append(begin.elapsed_time(end))
        metric_peak=max(metric_peak,torch.cuda.max_memory_allocated()/2**20)
    f6.require(len(images)==749 and len({row["key"] for row in images})==749,"F6 final evaluation count")
    fields=total.cpu().tolist()
    average=risk_sums[:,0]/n_tiles
    constant_ce=float(-torch.special.xlogy(average,average).sum())
    constant_brier=float((risk_sums[:,1]/n_tiles-average.square()).sum())
    reliability_rows=[dict(policy=policy,bin=i,n=len(a),predicted=float(np.mean(a,axis=0)[0]),
                           observed=float(np.mean(a,axis=0)[1])) for i,a in sorted(reliability.items())]
    return images,risks,capacities,transitions,reliability_rows,exemplars,dict(
        validation_loss=fields[0]/len(images),fusion_median_ms=float(np.median(timings[5:])),
        replay_peak_allocated_mib=metric_peak,
        risk_ce=sum(r["ce"]*r["valid_tiles"] for r in risks)/n_tiles,
        risk_kl=sum(r["kl"]*r["valid_tiles"] for r in risks)/n_tiles,
        risk_brier=sum(r["brier"]*r["valid_tiles"] for r in risks)/n_tiles,
        constant_val_risk_ce=constant_ce,constant_val_risk_kl=constant_ce-conditional_entropy/n_tiles,
        constant_val_risk_brier=constant_brier)


def paired(images):
    historic=f6.G4.rows(g11.OUT/"replay_per_image.csv")
    table_by={(r["model"],r["key"]):r for r in historic if r["split"]=="val" and r["model"] in f6.VOTES}
    out=[]
    for model in f6.VOTES:
        for group,(lo,hi) in SMALL.items():
            selected=[r for r in images if lo<=r["lesion_fraction"]<hi]
            if not selected:
                continue
            for k in ("dice","iou","bf1_2px"):
                delta=np.array([r[k]-float(table_by[model,r["key"]][k]) for r in selected])
                lo_ci,hi_ci=paired_ci(delta,seed=42)
                out.append(dict(reference=model,group=group,metric=k,n=len(delta),
                                effect=float(delta.mean()),ci_low=lo_ci,ci_high=hi_ci))
    return out


def comparison(policy,row):
    historical=f6.G4.rows(ROOT/"reports/g8_architecture_pilot"/f"comparison_{'gap_constrained' if policy=='constrained' else 'unconstrained'}.csv")
    result=[]
    for ref in historical:
        if ref["model"] in ("B01","B02","B03","B04","B05","B06","B07"):
            result.append({key:ref.get(key) for key in ("model","state","epoch",*QUALITY,"loss_gap","dice_gap","iou_gap")})
    name={"E0-A":"G9-A","E0-B":"G9-B","E0-W":"G10-W"}
    for src in f6.G4.rows(g11.OUT/"comparison.csv"):
        result.append(dict(model=name.get(src["model"],src["model"]),state="G11_FROZEN",
                           epoch={"E0-A":14,"E0-B":8,"E0-W":13}.get(src["model"]),
                           **{k:src.get("val_"+k) for k in QUALITY},
                           **{k:src.get(k) for k in ("loss_gap","dice_gap","iou_gap")}))
    result.append({key:row.get(key) for key in result[0]})
    return result


def plot(history,comparison,subgroups,capacity_rows,risk,reliability,exemplars):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    dest=REPORT/"figures"
    dest.mkdir(exist_ok=True)
    main=next(r for r in comparison if r["model"]=="F6")
    fig, axes=plt.subplots(2, 4, figsize=(16,8),layout="constrained")
    for ax,(title,fields) in zip(axes.flat,(
        ("Loss",("train_monitor_loss","validation_loss")),("Dice",("train_monitor_f1","validation_f1")),
        ("IoU",("train_monitor_iou","validation_iou")),("Loss Gap",("loss_gap",)),
        ("Dice Gap",("f1_gap",)),("IoU Gap",("iou_gap",)),("Risk KL",("training_risk",)),
        ("Loss phân đoạn",("training_segmentation",))),strict=True):
        for key in fields:
            ax.plot([r["epoch"] for r in history],[r[key] for r in history],label=key)
        if "Gap" in title:
            ax.axhline(.1,color="red",linestyle="--",linewidth=.8)
        if main["epoch"]:
            ax.axvline(main["epoch"], color="gray",linestyle=":",linewidth=.9)
        ax.set(title=title,xlabel="Vòng")
        ax.legend(fontsize=8)
    fig.savefig(dest/"training_curves.png",dpi=150)
    plt.close(fig)
    selection=[r for r in comparison if r["model"] in ("G9-A","G9-B","G10-W","E1","E2","E3","F6") and r["dice"] not in (None,"")]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for i,key in enumerate(("dice","iou","bf1_2px")):
        x=np.arange(len(selection))
        axes[0].bar(x+(i-1)*.24,[float(r[key])*100 for r in selection],width=.22,label=key)
    axes[0].set(xticks=x,xticklabels=[r["model"] for r in selection],ylabel="%",title="Xác thực")
    grouped=defaultdict(dict)
    for item in subgroups:
        grouped[item["model"]][item["group"]]=float(item["dice"])*100
    if grouped:
        x=np.arange(len(grouped))
        for i,key in enumerate(("under1","under5")):
            axes[1].bar(x+(i-.5)*.3,[v[key] for v in grouped.values()],.28,label=key)
        axes[1].set(xticks=x,xticklabels=list(grouped),ylabel="Dice (%)",title="Tổn thương nhỏ")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.savefig(dest/"validation_and_small_lesions.png",dpi=150)
    plt.close(fig)
    if not capacity_rows:
        return
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    for ax,title,names in ((axes[0,0],"Capacity",jrc.CAPACITY_ORDER[1:7]),(axes[0,1],"Shapley",INTERACTIONS[:3]),
                           (axes[0,2],"Tương tác cặp",INTERACTIONS[3:6]),(axes[1,0],"Möbius bậc ba",("mobius_ABC",))):
        ax.boxplot([[r["mean"] for r in capacity_rows if r["measure"]==k and r["context"]=="tile"] for k in names])
        ax.set(title=title,xticks=range(1,len(names)+1),xticklabels=names)
        ax.tick_params(axis="x",labelrotation=16)
    axes[1,1].plot([0,1],[0,1],"--",color="gray")
    axes[1,1].scatter([r["predicted"] for r in reliability],[r["observed"] for r in reliability])
    axes[1,1].set(xlabel="Xác suất cả ba sai",ylabel="Tỷ lệ quan sát",title="Hiệu chuẩn rủi ro vùng")
    axes[1,2].bar(("Nền","Tổn thương"),[mean(risk,"class0_joint_error_pred"),mean(risk,"class1_joint_error_pred")],
                  alpha=.5,label="Dự đoán")
    axes[1,2].scatter(("Nền","Tổn thương"),[mean(risk,"class0_joint_error_obs"),mean(risk,"class1_joint_error_obs")],
                      label="Quan sát")
    axes[1,2].set_title("Khối xác suất cả ba sai")
    axes[1,2].legend()
    fig.savefig(dest/"risk_and_interactions.png",dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    ax.boxplot([[r["abs_mean"] for r in capacity_rows if r["measure"]==k and r["context"]=="tile"]
                for k in NON_ADDITIVE],tick_labels=NON_ADDITIVE)
    ax.set(ylabel="Trung bình |hệ số| theo ảnh",title="Mức độ phi cộng tính của capacity")
    fig.savefig(dest/"additive_collapse.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12,6),layout="constrained")
    for row,(_,key,rgb,gt,e1,f6mask) in zip(axes,exemplars.values(),strict=True):
        for ax,im,title in zip(row,(rgb,gt,e1,f6mask),("RGB","Nhãn gốc","E1","F6"),strict=True):
            ax.imshow(im,cmap="gray",vmin=0,vmax=1)
            ax.set_title(title)
            ax.set_axis_off()
        row[0].set_title(key.split("/",1)[1],fontsize=8)
    fig.savefig(dest/"qualitative_masks.png",dpi=150)
    plt.close(fig)


def finish(model,val,cfg,path,identity,state,attrs,proof):
    torch.cuda.synchronize()
    started=time.perf_counter()
    history=state["history"]
    best,eligible=G4.selected_epochs(history)
    results={}
    all_risk,all_cap,all_trans,all_pairs,all_small,all_reliability=[],[],[],[],[],[]
    primary_data=None
    checked={}
    for policy,epoch,checkpoint in (("constrained",eligible,"best_gap_constrained.pt"),
                                    ("unconstrained",best,"best_val_dice.pt")):
        if not epoch:
            results[policy]=dict(model="F6",state="NO_ELIGIBLE_CHECKPOINT",epoch=None)
            continue
        saved=torch.load(path/checkpoint,map_location="cpu",weights_only=True)
        f6.require(saved["identity"]==identity and saved["epoch"]==epoch,"F6 checkpoint provenance changed")
        model.load_state_dict(saved["model"],strict=True)
        if epoch not in checked:
            torch.cuda.reset_peak_memory_stats()
            checked[epoch]=checkpoint_analysis(model,val,cfg,policy)
        images,risk,cap,trans,reliability,exemplars,resource=checked[epoch]
        sub=groups(images)
        all_row=next(r for r in sub if r["group"]=="all")
        h=history[epoch-1]
        f6.require(abs(all_row["dice"]-h["validation_f1"])<1e-6
                   and abs(resource["validation_loss"]-h["validation_loss"])<1e-5,
                   "F6 validation replay differs")
        row=dict(model="F6",state="ELIGIBLE" if policy=="constrained" else "BEST_VAL",
                 epoch=epoch,**all_row,loss_gap=h["loss_gap"],dice_gap=h["f1_gap"],iou_gap=h["iou_gap"],
                 monitor_loss=h["train_monitor_loss"],monitor_dice=h["train_monitor_f1"],
                 monitor_iou=h["train_monitor_iou"],**resource,checkpoint_sha256=G4.digest(path/checkpoint))
        results[policy]=row
        pairs=paired(images)
        all_pairs.extend(dict(policy=policy,**r) for r in pairs)
        all_small.extend(dict(policy=policy,model="F6",**r) for r in sub)
        all_risk.extend(dict(policy=policy,**r) for r in risk)
        all_cap.extend({**r,"policy":policy} for r in cap)
        all_trans.extend({**r,"policy":policy} for r in trans)
        all_reliability.extend({**r,"policy":policy} for r in reliability)
        csv_out(REPORT/f"{policy}_validation_per_image.csv",images)
        if policy=="constrained":
            primary_data=(cap,risk,reliability,exemplars)
    historical_small=f6.G4.rows(g11.OUT/"subgroup_comparison.csv")
    fields=("group","n",*QUALITY,"fpr","fnr","missed","components","fp_high_far","fn_high_far")
    for old in historical_small:
        if old["split"]=="val" and old["model"] in f6.VOTES:
            all_small.append(dict(policy="g11_frozen",model=old["model"],**{k:old.get(k) for k in fields}))
    cap_summary,risk_summary=[],[]
    for name,(lo,hi) in SMALL.items():
        cap_subset=[r for r in all_cap if lo<=r["lesion_fraction"]<hi]
        for (policy,context,measure),items in group_by(cap_subset, ("policy","context","measure")).items():
            cap_summary.append(dict(policy=policy,group=name,context=context,measure=measure,n=len(items),
                                    **moments([x["mean"] for x in items]),mean_abs=mean(items,"abs_mean")))
        risk_subset=[r for r in all_risk if lo<=r["lesion_fraction"]<hi]
        for (policy,),items in group_by(risk_subset,("policy",)).items():
            fields=("ce","kl","brier",*(f"class{cls}_{field}" for cls in (0,1) for field in
                    ("prevalence_pred","prevalence_obs","joint_error_pred","joint_error_obs","conditional_joint_brier")))
            measures={}
            for field in fields:
                values=[r[field] for r in items if r[field] is not None]
                measures[field]=float(np.mean(values)) if values else None
            risk_summary.append(dict(policy=policy,group=name,n=len(items),**measures))
    for stem,data in (("risk_diagnostics",all_risk),("capacity_diagnostics",all_cap),
                      ("interaction_analysis",cap_summary),("small_lesion_comparison",all_small),
                      ("error_transition_analysis",all_trans),("paired_statistics",all_pairs),
                      ("risk_reliability",all_reliability),("risk_by_lesion_size",risk_summary)):
        csv_out(REPORT/f"{stem}.csv",data)
    for policy,row in results.items():
        data=comparison(policy,row)
        csv_out(REPORT/f"comparison_{'gap_constrained' if policy=='constrained' else 'unconstrained'}.csv", data)
    main=results["constrained"]
    e1=next(r for r in G4.rows(g11.OUT/"comparison.csv") if r["model"]=="E1")
    main_small={r["group"]:r for r in all_small if r["policy"]=="constrained"}
    if eligible:
        target=main["dice"]>=.76 and main["iou"]>=.65 and main["bf1_2px"]>=.35
        strong=(main["dice"]>=.7611 and main["dice"]-float(e1["val_dice"])>=.005
                and main["iou"]>float(e1["val_iou"]) and main["bf1_2px"]>=max(.35,float(e1["val_bf1_2px"])-.01))
        guard=(main_small["under1"]["dice"]>=.4749 and main_small["under5"]["dice"]>=.6031
               and main_small["under5"]["fpr"]<=.0444)
        decision="GO_ABLATION" if target and strong and guard else ("BORDERLINE" if main["dice"]>float(e1["val_dice"]) else "NO-GO")
    else:
        target=strong=guard=False
        decision="NO_ELIGIBLE_CHECKPOINT"
    e3=next(r for r in G4.rows(g11.OUT/"comparison.csv") if r["model"]=="E3")
    total_parameters=int(e3["parameters"])+proof["parameters"]
    estimated_ms=None
    if eligible:
        estimated_ms=float(e3["sequential_forward_median_ms"])-float(e3["fusion_cache_median_ms"])+main["fusion_median_ms"]
    G4.save_json(REPORT/"evaluation_summary.json",dict(results=results,target_met=target,
        strong_signal=strong,small_lesion_guard=guard,decision=decision,test_locked=True,
        total_inference_parameters=total_parameters,trainable=proof["parameters"],
        estimated_inference_median_ms=estimated_ms, training_seconds=sum(r["duration_s"] for r in history)))
    plot(history,comparison("constrained",main),[r for r in all_small if r["group"] in ("under1","under5")
         and r["policy"] in ("constrained","g11_frozen")],*(primary_data or ([],[],[],{})))
    report=["# G11-F — JRC-Choquet Full",
            f"Kết luận {decision}. TARGET MET = {target}. STRONG SIGNAL = {strong}. Giới hạn tổn thương nhỏ = {guard}.",
            "Seed 42. In-sample stacking trên Train, Validation đã được dùng nhiều lượt. Test khóa. "
            "Chỉ có lượt F6. Các ablation F1–F5 và DECF vẫn hoãn.",
            "## Kết quả",
            table(["Quy tắc","Vòng",*QUALITY,"Loss Gap","Dice Gap","IoU Gap"],
                  [(tag,r.get("epoch"),*(r.get(k) for k in QUALITY),
                    r.get("loss_gap"),r.get("dice_gap"),r.get("iou_gap")) for tag,r in results.items()]),
            "## Chênh lệch ghép cặp theo ảnh",
            table(["Quy tắc","Đối chứng","Chỉ số","Hiệu ứng","CI thấp","CI cao"],
                  [(r["policy"],r["reference"],r["metric"],r["effect"],r["ci_low"],r["ci_high"])
                   for r in all_pairs if r["group"]=="all"]),
            "## Chi phí",
            f"Tham số toàn bộ ba chuyên gia và fusion {total_parameters:,}. "
            f"Tham số cập nhật {proof['parameters']:,}. Ba lần forward chuyên gia và một lần forward fusion. "
            f"Độ trễ tổng ước lượng từ G11 và lần đo fusion {estimated_ms} ms. "
            f"Đỉnh cấp phát khi huấn luyện fusion {state['peak_mib']:.0f} MiB. "
            f"Đỉnh cấp phát chuyên gia khi suy luận tuần tự khoảng 1.011 MiB theo G11; "
            f"đỉnh fusion khi đánh giá {main.get('replay_peak_allocated_mib')} MiB. "
            f"Thời gian phân tích checkpoint {time.perf_counter()-started:.1f} giây.",
            "## Kiểm tra rủi ro và tính cộng",
            table(["Đo trên Validation","Risk head","Phân bố hằng khớp trên Validation"],
                  [(k,main.get(f"risk_{k}"),main.get(f"constant_val_risk_{k}")) for k in ("ce","kl","brier")]),
            "Phân bố hằng được ước lượng hồi cứu trên Validation để đo mốc tốt nhất cho dự báo hằng. "
            "Mốc này dùng cho chẩn đoán sau huấn luyện. Các hệ số bậc hai và ba được báo theo trị tuyệt đối "
            "để tránh việc hệ số trái dấu triệt tiêu khi tính trung bình.",
            table(["Hệ số Möbius","Trung bình |hệ số| tại checkpoint chính"],
                  [(r["measure"],r["mean_abs"]) for r in cap_summary if r["context"]=="tile"
                   and r["group"]=="all" and r["policy"]=="constrained" and r["measure"] in NON_ADDITIVE]),
            "## Phạm vi diễn giải",
            "So sánh E3 giữ đúng ba chuyên gia. E1 là đối chứng chất lượng mạnh nhất và rẻ hơn về số forward. "
            "Capacity và interaction là thống kê mô tả. Cần ablation 2-additive và đối chứng theo thứ tự "
            "trước khi quy mức tăng cho tương tác bậc ba. Độ bất định ghép ảnh không đo độ biến thiên qua seed."]
    (REPORT/"G11F_FINAL_REPORT.md").write_text("\n\n".join(report)+"\n",encoding="utf-8")
    G4.heartbeat(path,"COMPLETED","report_ready",epoch=len(history),decision=decision,test_locked=True)


def group_by(rows,keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result
