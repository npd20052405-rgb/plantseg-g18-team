"""G8 outputs from committed Validation artifacts, including paired image CIs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .clean_v1 import rows
from .g7_boundary_report import csv_out, paired_ci, table

ROOT=Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def smoke_report(out, records):
    lines=["# G8 — CUDA smoke","Batch vật lý 2, effective batch 8, 512², AMP FP16.",
           table(["Run","Kết quả","Tham số","Gate / capacity","Allocated MiB","Reserved MiB","Giây/effective step","Ghi chú"],
                 [(n,r["state"],r.get("parameters"),r.get("gate_parameters"),r.get("peak_allocated_mib"),
                   r.get("peak_reserved_mib"),r.get("step_s"),r.get("reason")) for n,r in records.items()])]
    (out/"G8_SMOKE_REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")


def area_metrics(records, lo, hi):
    selected=[r for r in records if lo<=float(r["lesion_fraction"])<hi]
    if not selected:
        return {}
    tp,fp,fn,tn=(sum(int(r[k]) for r in selected) for k in ("tp","fp","fn","tn"))
    return dict(n=len(selected),dice=np.mean([float(r["dice"]) for r in selected]),
                iou=np.mean([float(r["iou"]) for r in selected]),fpr=fp/(fp+tn) if fp+tn else None,
                fnr=fn/(fn+tp) if fn+tp else None,missed=sum(int(r["missed"]) for r in selected) if "missed" in selected[0] else None)


def summary_row(name, state, result, folder, policy, eligible):
    result=result or {}
    stats=result.get("validation",{}).get("macro",{})
    log=result.get("best_monitor",{})
    row={"model":name,"state":state,"policy":policy,"epoch":result.get("best_epoch"),"epochs":result.get("epochs"),
         "eligible_epochs":eligible}
    row.update({k:stats.get(k) for k in ("dice","iou","miou","precision","recall","bf1_2px","bf1_0.75pct","boundary_iou_2pct")})
    row.update(loss_gap=log.get("loss_gap"),dice_gap=log.get("f1_gap"),iou_gap=abs(
        log["train_monitor_iou"]-log["validation_iou"]) if "train_monitor_iou" in log else None,
        train_monitor_loss=log.get("train_monitor_loss"),validation_loss=log.get("validation_loss"),
        parameters=result.get("parameters"),allocated_mib=result.get("peak_cuda_mib"),
        reserved_mib=result.get("training_peak_reserved_mib",result.get("peak_cuda_reserved_mib")),
        seconds=result.get("training_seconds"),latency_ms=result.get("latency",{}).get("median_ms"))
    geo=folder/f"{policy}_validation_metrics.csv"
    records=rows(geo) if result and geo.is_file() else []
    for group,lo,hi in (("under1",0,.01),("under5",0,.05),("s2",.01,.05),("s3",.05,.1),("s4",.1,1.01),("all",0,1.01)):
        a=area_metrics(records,lo,hi)
        for k in ("n","dice","iou","fpr","fnr","missed"):
            row[f"{group}_{k}"]=a.get(k)
    path=folder/f"{policy}_error_pixels.csv"
    error_rows=rows(path) if result and path.is_file() else []
    for k in ("fp_high","fn_high","fp_high_far","fn_high_far","fp_bce","fn_bce","fp_far","fn_far","fp_far_bce","fn_far_bce"):
        row[k]=None if not error_rows else (float(np.mean([float(r[k]) for r in error_rows]))
                        if k.endswith("_bce") else sum(int(r[k]) for r in error_rows))
    return row,records


def plots(out, run, order, comparison, mechanism):
    for name in order:
        path=run/name/"history.csv"
        if not path.is_file():
            continue
        history=rows(path)
        epochs=[int(r["epoch"]) for r in history]
        fig, axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
        groups=(("Loss",("train_monitor_loss","validation_loss")),("Dice",("train_monitor_f1","validation_f1")),
                ("IoU",("train_monitor_iou","validation_iou")),("Gap",("loss_gap","f1_gap","iou_gap")),
                ("BCE",("train_monitor_bce","validation_bce")),
                ("Soft Dice loss",("train_monitor_soft_dice_loss","validation_soft_dice_loss")))
        for ax,(title,fields) in zip(axes.flat,groups,strict=True):
            for key in fields:
                ax.plot(epochs,[float(r[key]) for r in history],label=key)
            if title=="Gap":
                ax.axhline(.1,ls="--",color="gray")
            selected=next(r["epoch"] for r in comparison if r["model"]==name)
            if selected:
                ax.axvline(selected,ls=":",color="gray")
            ax.set(title=title,xlabel="Epoch")
            ax.legend(fontsize=7)
        fig.savefig(out/f"{name}_curves.png",dpi=150)
        plt.close(fig)
    ok=[r for r in comparison if r["dice"] is not None]
    if ok:
        fig, axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
        for ax,fields,title in ((axes[0],("dice","iou","bf1_2px"),"Checkpoint chính, Validation"),
                               (axes[1],("under1_dice","under5_dice"),"Dice theo nhóm diện tích")):
            x=np.arange(len(ok))
            for i,k in enumerate(fields):
                ax.bar(x+i*.23,[r[k] if r[k] is not None else np.nan for r in ok],.23,label=k)
            ax.set_xticks(x,[r["model"] for r in ok],rotation=40)
            ax.set(title=title,ylabel="Tỷ lệ [0–1]")
            ax.legend()
        fig.savefig(out/"validation_and_sizes.png",dpi=150)
        plt.close(fig)
    main={name:d for (name,policy),d in mechanism.items() if policy=="constrained" and d}
    if main:
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
        for name,d in main.items():
            axes[0].plot(("L","R","G"),d["other_branch_correct_given_branch_wrong"],"o-",label=name)
        axes[0].set(title="Có nhánh khác đúng khi nhánh này sai",ylabel="Tỷ lệ macro theo ảnh [0–1]")
        axes[0].legend()
        gates={name:d for name,d in main.items() if "weight_histogram" in d}
        if gates:
            for name,d in gates.items():
                a=np.asarray(d["weight_histogram"])
                axes[1].bar(np.arange(10)/10+.05,a.mean(0),width=.08,alpha=.4,label=name)
            axes[1].set(title="Phân bố trọng số, trung bình 9 hệ số",xlabel="Trọng số",ylabel="Tỷ lệ")
            axes[1].legend()
        fig.savefig(out/"fusion_diagnostics.png",dpi=150)
        plt.close(fig)


def final_report(run,out,proof,order):
    import shutil
    histories={}
    comparison={"constrained":[],"unconstrained":[]}
    per_image={}
    mechanisms={}
    diagnostics=out/"diagnostics"
    diagnostics.mkdir(exist_ok=True)
    historical={
        "F0":ROOT/"runs/g7_2_generalization/P0","P1":ROOT/"runs/g7_2_generalization/P1",
        **{f"B{i:02}":ROOT/"runs/g4_baseline_v3"/f"B{i:02}" for i in range(1,5)},
        **{f"B{i:02}":ROOT/"runs/g4_baseline_v3_continuation"/f"B{i:02}" for i in range(5,9)}}
    historical["B06"]=ROOT/"runs/g4_baseline_v3_continuation/B06_recovery_amp256"
    folders={**historical,**{name:run/name for name in order}}
    for name,folder in folders.items():
        status=folder/"status.json"
        state=read(status).get("state","UNKNOWN") if status.exists() else "BLOCKED"
        history=next((folder/n for n in ("history.csv","training.csv") if (folder/n).is_file()),None)
        h=rows(history) if history else []
        histories[name]=h
        eligible=sum(float(r["loss_gap"])<.1 and float(r["f1_gap"])<.1 for r in h)
        for policy in comparison:
            source=folder/f"{policy}_validation_summary.json"
            result=read(source) if source.exists() and state=="COMPLETED" else None
            label="NO_ELIGIBLE_CHECKPOINT" if not result and policy=="constrained" and state=="COMPLETED" else state
            record,records=summary_row(name,label,result,folder,policy,eligible)
            record["reason"]=read(status).get("reason",read(status).get("error")) if status.is_file() else None
            record["counted_macs"]=proof["runs"].get(name,{}).get("estimate",{}).get("counted_macs")
            if name=="F0":
                record["counted_macs"]=proof["runs"]["S1"].get("estimate",{}).get("counted_macs")
            comparison[policy].append(record)
            per_image[name,policy]=records
            if result and result.get("mechanism"):
                mechanisms[name,policy]=result["mechanism"]
                (diagnostics/f"{name}_{policy}_fusion.json").write_text(
                    json.dumps(result["mechanism"],ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            pixel=folder/f"{policy}_error_pixels.csv"
            if pixel.is_file():
                shutil.copyfile(pixel,diagnostics/f"{name}_{policy}_error_pixels.csv")
    for policy,data in comparison.items():
        csv_out(out/f"comparison_{'gap_constrained' if policy=='constrained' else 'unconstrained'}.csv",data)
    csv_out(out/"comparison.csv",comparison["constrained"]+comparison["unconstrained"])

    main={r["model"]:r for r in comparison["constrained"]}
    ci_rows=[]
    contrasts=(("F1","F0"),("F2","F1"),("F3","F1"),("F4","F2"),("F4","F3"),("S1","F0"))
    for left,right in contrasts:
        for policy in comparison:
            a={r["key"]:r for r in per_image[left,policy]}
            b={r["key"]:r for r in per_image[right,policy]}
            if not a or not b:
                continue
            if set(a)!=set(b) or len(a)!=749:
                raise ValueError("Integrity error: paired Validation IDs differ")
            for metric in ("dice","iou","bf1_2px"):
                delta=np.array([float(a[k][metric])-float(b[k][metric]) for k in sorted(a)])
                ci=paired_ci(delta)
                ci_rows.append(dict(comparison=left+"−"+right,policy=policy,metric=metric,n=len(delta),
                                    difference=delta.mean(),lower=ci[0],upper=ci[1]))
    if ci_rows:
        csv_out(out/"paired_bootstrap.csv",ci_rows)
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    plots(figures,run,order,comparison["constrained"],mechanisms)
    decisions=[]
    for name in order:
        r=main[name]
        if r["dice"] is None:
            decisions.append((name,r["state"],False,False,False))
            continue
        small=(r["under5_dice"]>=.5684 and r["under1_dice"]>=.3822
               and r["under5_fpr"]<=main["F0"]["under5_fpr"]+.005
               and r["under1_fpr"]<=main["F0"]["under1_fpr"]+.005)
        target=r["dice"]>=.76 and r["iou"]>=.65 and r["bf1_2px"]>=.35
        late=any(int(h["epoch"])>3 and float(h["loss_gap"])<.1 and float(h["f1_gap"])<.1 for h in histories[name])
        promising=late and r["dice"]>main["F0"]["dice"] and r["iou"]>main["F0"]["iou"] and small
        decisions.append((name,"TARGET MET" if target else "PROMISING" if promising else "ELIGIBLE",late,small,target))
    f4,f2=main["F4"],main["F2"]
    fuzzy=None
    if f4["dice"] is not None and f2["dice"] is not None:
        diag=mechanisms.get(("F4","constrained"),{})
        informative=(max(diag.get("absolute_interaction_LR_LG_RG",[0]))>=.01 and
                     max(diag.get("within_image_weight_std",[0]))>=.01 and diag.get("dominant_weight_fraction",1)<.95)
        fuzzy=(f4["dice"]-f2["dice"]>=.005 and f4["iou"]>f2["iou"] and f4["bf1_2px"]>f2["bf1_2px"]
               and f4["under1_fpr"]<=main["F0"]["under1_fpr"]+.005
               and f4["under5_fpr"]<=main["F0"]["under5_fpr"]+.005 and informative)
    ranked=[main[n] for n in order if main[n]["dice"] is not None]
    leader=max(ranked,key=lambda r:r["dice"])["model"] if ranked else "—"

    def table_metrics(data):
        names=("model","state","epoch","epochs","eligible_epochs","dice","iou","miou","bf1_2px","precision","recall",
               "loss_gap","dice_gap","iou_gap","under1_dice","under5_dice")
        return table(names,[[r[k] for k in names] for r in data])
    lines=["# G8 — Báo cáo pilot","Test LOCKED. Seed 42. K0 tương ứng B04; F0 tương ứng P0.",
           "## Checkpoint chính",table_metrics(comparison["constrained"]),
           "## Best Validation Dice, phân tích phụ",table_metrics(comparison["unconstrained"]),
           "## Tài nguyên",
           table(["Run","Tham số","MAC đếm được","Allocated MiB","Reserved MiB","Giây huấn luyện","Latency ms"],
                 [(n,*(r[k] for k in ("parameters","counted_macs","allocated_mib","reserved_mib","seconds","latency_ms")))
                  for n,r in main.items()]),
           "Latency dùng forward FP16 batch 1 theo G4. MAC là phần conv/matmul torch.profiler nhận dạng tại 512², 2 FLOPs/MAC. Ô trống là phép đo chưa có.",
           "## Lỗi và cơ chế",
           table(["Run","FP tự tin","FN tự tin","FP xa GT tự tin","FN xa GT tự tin","FP BCE","FN BCE","Dice dưới 1%","Dice dưới 5%"],
                 [(n,*(main[n][k] for k in ("fp_high","fn_high","fp_high_far","fn_high_far","fp_bce","fn_bce","under1_dice","under5_dice")))
                  for n in order]),
           table(["Run","Nhánh khác đúng khi mỗi nhánh sai L/R/G","Entropy gate","Tương tác tuyệt đối","Tỷ lệ một hệ số >0,9"],
                 [(n,d.get("other_branch_correct_given_branch_wrong"),d.get("normalized_entropy"),
                   d.get("absolute_interaction_LR_LG_RG"),d.get("dominant_weight_fraction"))
                  for (n,p),d in mechanisms.items() if p=="constrained"]),
           "Xác suất, trọng số, Shapley và biến thiên capacity có trong diagnostics. Chúng mang tính mô tả. Các phân tích confidence ở lưới 512, nhóm tổn thương dùng diện tích GT gốc.",
           "## Ablation ghép theo ID",
           table(["Cặp","Policy","Metric","Delta","CI thấp","CI cao"],
                 [(r["comparison"],r["policy"],r["metric"],r["difference"],r["lower"],r["upper"]) for r in ci_rows]),
           "Bootstrap theo ảnh, 2.000 lần, CI 95%. Kết quả sau chọn checkpoint trên cùng Val mang tính khám phá.",
           "## Kết luận",
           table(["Run","Phân loại","Có epoch hợp lệ sau 3","Qua guardrails","Đạt mục tiêu"],decisions),
           f"Ứng viên G8 có Validation Dice cao nhất theo checkpoint chính là **{leader}**. Sàng lọc F4 so với F2: **{fuzzy}**.",
           "Kiểm tra capacity không suy biến yêu cầu ít nhất một tương tác tuyệt đối trung bình và độ lệch chuẩn trong ảnh ≥0,01, tỷ lệ tập trung vào một hệ số >0,9 dưới 95%. F2/F4 có gate cùng số tham số. F3 dùng capacity toàn cục. S1 so với F0, cùng kiến trúc với lịch bước được giải thích trong giao thức.",
           "Nếu F4 thiếu ưu thế trước F2 thì chưa có căn cứ cho đóng góp riêng của Choquet. Một seed và cùng Validation giới hạn kết luận. Xem comparison.csv cho các chỉ số đầy đủ và trường hợp thiếu dữ liệu. Chưa mở Test, chưa chạy multi-seed."]
    (out/"G8_FINAL_REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
