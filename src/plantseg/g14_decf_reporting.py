"""Verify the locked evaluator, then write G14 evidence and figures."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from . import g14_decf_statistics as stat
from .decf_ablation_reporting import write_csv
from .g7_boundary_report import table
from .g7_crps import require

MEANS = ("loss","bce","soft_dice","dice","iou","bf1_2px")
POOL = ("tp","fp","fn","tn","fp_change","fn_change")


def sensitivity(rows, history, e1):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["checkpoint_epoch"],row["alpha"],row["split"]].append(row)
    output = []
    for epoch in (2,12):
        for alpha in stat.ALPHAS:
            combined = dict(checkpoint_epoch=epoch,alpha=alpha)
            for split, count in (("monitor",512),("val",749)):
                items = by_case[epoch,alpha,split]
                require(len(items)==len({r["key"] for r in items})==count,"Validation/Monitor replay IDs differ")
                values = {k:float(np.mean([r[k] for r in items])) for k in MEANS}
                values.update({k:sum(r[k] for r in items) for k in POOL})
                for band,subset in [(b,[r for r in items if r["group"]==b]) for b in stat.BANDS]+[
                                    ("under5",[r for r in items if r["lesion_fraction"]<.05])]:
                    values[f"{band}_n"]=len(subset)
                    values[f"{band}_dice"]=float(np.mean([r["dice"] for r in subset])) if subset else None
                combined.update({f"{split}_{k}":v for k,v in values.items()})
                if alpha==0:
                    for k in ("loss","bce","dice","iou","bf1_2px"):
                        require(abs(values[k]-float(e1[f"{split}_{k}"]))<1e-5,f"E1 replay mismatch {split} {k}")
                if alpha==1:
                    h = history[epoch-1]
                    prefix = "train_monitor" if split=="monitor" else "validation"
                    check = {"loss":f"{prefix}_loss","dice":f"{prefix}_f1","iou":f"{prefix}_iou","bce":f"{split}_bce"}
                    for k,field in check.items():
                        require(abs(values[k]-float(h[field]))<1e-5, f"C7 epoch {epoch} replay mismatch {split} {k}")
            for k in ("loss","dice","iou"):
                combined[f"{k}_gap"]=abs(combined[f"val_{k}"]-combined[f"monitor_{k}"])
            combined["passes_both_descriptive"] = combined["loss_gap"]<.1 and combined["dice_gap"]<.1
            output.append(combined)
    require(all(r["val_under1_n"]==28 and r["val_under5_n"]==173 for r in output),"Validation size bands changed")
    return output


def pick(rows, **criteria):
    return next(row for row in rows if all(row.get(key)==value for key,value in criteria.items()))


def plot(out, gap, conf, region, transition, distribution, residual, alpha):
    out.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(out/f"{name}.png",dpi=160)
        plt.close(fig)

    c7 = gap[1:]
    epochs = [r["epoch"] for r in c7]
    fig,ax = plt.subplots(1,2,figsize=(13,4.5),layout="constrained")
    for k,title in (("signed_bce_gap","BCE"),("signed_soft_dice_gap","Soft Dice"),("signed_total_gap","Tổng")):
        ax[0].plot([0,*epochs],[r[k] for r in gap],marker=".",label=title)
    ax[0].axhline(.1,color="firebrick",linestyle=":",label="Ngưỡng gap")
    ax[0].set(title="Phân rã signed gap",xlabel="Epoch (0 = E1)",ylabel="Validation trừ Monitor")
    for k,title in (("monitor_loss","Train-Monitor"),("val_loss","Validation")):
        ax[1].plot([0,*epochs],[r[k] for r in gap],marker=".",label=title)
    ax[1].set(title="BCE + Soft Dice",xlabel="Epoch (0 = E1)",ylabel="Loss")
    for panel in ax:
        panel.legend()
    save(fig,"loss_and_signed_gaps")

    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for col,split in enumerate(("monitor","val")):
        a,b = axes[:,col]
        a.plot([0,1],[0,1],":",color="gray")
        for model in ("E1","C7_epoch2","C7_epoch12"):
            items=[r for r in conf if r["split"]==split and r["model"]==model
                   and r["scope"]=="lesion_ovr" and r["kind"]=="reliability" and r["pixels"]]
            a.plot([r["mean_probability"] for r in items],[r["observed_rate"] for r in items],marker=".",label=model)
            rows=[r for r in conf if r["split"]==split and r["model"]==model
                  and r["scope"]=="errors" and r["kind"]=="confidence_hist"]
            b.step([(r["lower"]+r["upper"])/2 for r in rows],[r["frequency"] for r in rows],where="mid",label=model)
        a.set(title=f"Reliability lớp tổn thương · {split}",xlabel="Xác suất dự đoán",ylabel="Tỷ lệ quan sát")
        b.set(title=f"Độ tự tin của pixel sai · {split}",xlabel="Xác suất lớp sai",ylabel="Tỷ lệ trong các pixel sai",xlim=(.48,1.01))
        a.legend()
        b.legend()
    save(fig,"calibration_and_confidence")

    fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    models=("E1","C7_epoch2","C7_epoch12")
    x=np.arange(len(models))
    for j,route in enumerate(("agreement","disagreement")):
        delta=[pick(region,model=m,split="val",label="all",region=route)["bce_global_contribution"]
              -pick(region,model=m,split="monitor",label="all",region=route)["bce_global_contribution"] for m in models]
        axes[0].bar(x+j*.35,delta,.34,label=route)
    axes[0].set(xticks=x+.175,xticklabels=models,title="Đóng góp BCE Gap theo vùng",ylabel="Val − Monitor")
    focus=[r for r in transition if r["model"]=="C7_epoch2" and r["split"]=="val"]
    axes[1].bar(np.arange(8)-.18,[r["fixed"] for r in focus],.34,label="Sai → đúng")
    axes[1].bar(np.arange(8)+.18,[r["new_errors"] for r in focus],.34,label="Đúng → sai")
    axes[1].set(xticks=range(8),xticklabels=[f"{r['state']}\n{r['label']}" for r in focus],title="Chuyển trạng thái lỗi C7 epoch 2",ylabel="Pixel")
    axes[1].tick_params(axis="x",labelrotation=35,labelsize=7)
    for a in axes:
        a.legend()
    save(fig,"agreement_and_recovery")

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for split in ("monitor","val","train_full"):
        data=[pick(distribution,kind="summary",split=split,group=b) for b in stat.BANDS]
        axes[0].plot(stat.BANDS,[r["joint_error_rate"]*100 for r in data],marker="o",label=split)
        axes[1].plot(stat.BANDS,[r["image_fraction"]*100 for r in data],marker="o",label=split)
    axes[0].set(title="Tỷ lệ hai expert cùng sai theo nhóm",ylabel="% pixel")
    axes[1].set(title="Phân bố kích thước tổn thương",ylabel="% ảnh")
    for a in axes:
        a.legend()
    save(fig,"train_validation_distribution_shift")

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for i,route in enumerate(("JER","DCR")):
        contexts=("all","E1_wrong","corrected","new_wrong")
        for j,(split,color) in enumerate((("monitor","#276278"),("val","#bd5328"))):
            rows=[pick(residual,model="C7_epoch2",split=split,group="all",route=route,subset=k) for k in contexts]
            for x,r in enumerate(rows):
                axes[i].plot([x+j*.15]*3,[r["abs_median"],r["abs_p90"],r["abs_p99"]],marker="o",color=color,
                             label=split if x==0 else None)
        axes[i].set(xticks=range(4),xticklabels=contexts,ylabel="|Residual| (logit)",title=f"{route} · P50, P90, P99")
        axes[i].legend()
    save(fig,"residual_magnitude_quantiles")

    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for a,(key,title) in zip(axes.flat,(("val_dice","Validation Dice"),("val_iou","Validation IoU"),
                                         ("loss_gap","Loss Gap"),("val_under1_dice","Dice · dưới 1%")),strict=True):
        for epoch in (2,12):
            data=[r for r in alpha if r["checkpoint_epoch"]==epoch]
            a.plot([r["alpha"] for r in data],[r[key] for r in data],marker="o",label=f"C7 epoch {epoch}")
        if key=="loss_gap":
            a.axhline(.1,color="firebrick",linestyle=":",label="Gap 0,1")
        if key=="val_under1_dice":
            for epoch in (2,12):
                data=[r for r in alpha if r["checkpoint_epoch"]==epoch]
                a.plot([r["alpha"] for r in data],[r["val_under5_dice"] for r in data],linestyle="--",label=f"Dưới 5%, e{epoch}")
        a.set(title=title,xlabel="Alpha cố định")
        a.legend(fontsize=8)
    save(fig,"alpha_sensitivity_and_small_lesions")


def diagnose(gap, confidence, regions, transitions, shift, residual, alpha):
    e1,c7 = gap[0],gap[2]
    bce = c7["signed_bce_gap"]-e1["signed_bce_gap"]
    soft = c7["signed_soft_dice_gap"]-e1["signed_soft_dice_gap"]
    increase = bce+soft
    def classify_component(value,other):
        return "SUPPORTED" if value>0 and value>other else "PARTIALLY SUPPORTED" if value>0 else "NOT SUPPORTED"
    count = lambda model,scope:pick(confidence,model=model,split="val",kind="outcome",scope=scope)
    old,new = count("E1","errors"),count("C7_epoch2","errors")
    hc = [new[f"wrong_ge{t}_per_pixel"]-old[f"wrong_ge{t}_per_pixel"] for t in (90,95,99)]
    hc_counts = [new[f"wrong_ge{t}_pixels"]-old[f"wrong_ge{t}_pixels"] for t in (90,95,99)]
    # The per-error score and counts have different denominators and interpretations.
    h3 = ("SUPPORTED" if all(d>0 for d in hc_counts) and new["mean_confidence"]>old["mean_confidence"]
          else "PARTIALLY SUPPORTED" if any(d>0 for d in hc_counts) or new["mean_confidence"]>old["mean_confidence"]
          else "NOT SUPPORTED")
    route_rows=[]
    for route in ("agreement","disagreement"):
        def route_gap(model):
            return (pick(regions,model=model,split="val",region=route,label="all")["bce_global_contribution"]
                    -pick(regions,model=model,split="monitor",region=route,label="all")["bce_global_contribution"])
        ep,before = route_gap("C7_epoch2"),route_gap("E1")
        route_rows.append((route,before,ep,ep-before))
    matched=[r for r in transitions if r["model"]=="C7_epoch2" and r["split"]=="val"]
    burden = {head:sum(r["new_errors"] for r in matched if (r["state"] in ("both_correct","both_wrong"))==agreement)
              for head,agreement in (("JER",True),("DCR",False))}
    gains = {head:sum(r["fixed"] for r in matched if (r["state"] in ("both_correct","both_wrong"))==agreement)
             for head,agreement in (("JER",True),("DCR",False))}
    new_fn = sum(r["new_fn"] for r in matched)-sum(r["fixed_fn"] for r in matched)
    reduction_fp = sum(r["fixed_fp"] for r in matched)-sum(r["new_fp"] for r in matched)
    half,after=(pick(alpha,checkpoint_epoch=2,alpha=a) for a in (.5,1.))
    h4 = "PARTIALLY SUPPORTED" if half["loss_gap"]<after["loss_gap"] else "NOT SUPPORTED"
    all_train = pick(shift,kind="summary",split="train_full",group="all")
    mt = pick(shift,kind="summary",split="monitor",group="all")
    vv = pick(shift,kind="summary",split="val",group="all")
    h6 = "PARTIALLY SUPPORTED" if vv["joint_error_rate"]>mt["joint_error_rate"] else "INCONCLUSIVE"
    diagnostics = [
        ("H1 — BCE chi phối",classify_component(bce,soft),
         f"BCE tăng phần signed gap {bce:+.5f}, bằng {bce/increase:.1%} mức tăng so với E1." if increase else f"BCE thay đổi {bce:+.5f}.",
         f"Soft Dice cũng thay đổi {soft:+.5f}. Đây là phân rã theo số học."),
        ("H2 — Soft Dice chi phối",classify_component(soft,bce),
         f"Soft Dice Gap thay đổi {soft:+.5f} và có thể ảnh hưởng quyết định ở ngưỡng 0,1.",
         f"So với mức thay đổi BCE {bce:+.5f}, cần phân biệt đóng góp và thành phần lớn nhất."),
        ("H3 — Tăng lỗi tự tin cao",h3,
         f"Số lỗi Validation ở ngưỡng 0,90/0,95/0,99 thay đổi {hc_counts[0]:+,}/{hc_counts[1]:+,}/{hc_counts[2]:+,}. "
         f"Tự tin trung bình trên pixel sai {old['mean_confidence']:.2%} → {new['mean_confidence']:.2%}.",
         "Số lỗi và confidence có thể thay đổi vì thành phần FP/FN thay đổi. So sánh thêm theo từng loại lỗi và calibration."),
        ("H4 — Residual quá mạnh",h4,
         f"Ở điểm cố định alpha 0,50, Loss Gap {half['loss_gap']:.5f}, so với {after['loss_gap']:.5f} ở alpha 1. "
         f"Dice tương ứng là {half['val_dice']:.2%} và {after['val_dice']:.2%}.",
         "Thu nhỏ đồng thời cả hai nhánh là đối chứng độ nhạy. Chưa xác định biên độ riêng theo nhánh hay cấu hình V2."),
        ("H5 — Bảo toàn chưa tốt", "PARTIALLY SUPPORTED" if new_fn>0 or any(burden[k]>gains[k] for k in burden) else "INCONCLUSIVE",
         f"JER sai→đúng {gains['JER']:,}, đúng→sai {burden['JER']:,}. DCR tương ứng {gains['DCR']:,} và {burden['DCR']:,}. "
         f"FP giảm ròng {reduction_fp:,}, FN tăng ròng {new_fn:,}.",
         "Đếm micro pixel và rủi ro giữ đúng có mẫu số khác macro Dice. Tách nền, tổn thương và kích thước ảnh khi diễn giải."),
        ("H6 — Lệch phân bố đầu vào",h6,
         f"Joint error Monitor {mt['joint_error_rate']:.2%}, Validation {vv['joint_error_rate']:.2%}, toàn Train {all_train['joint_error_rate']:.2%}.",
         "Cả expert và DECF từng học từ Train. Phân bố lesion, độ khó và tính lạc quan của in-sample stacking có thể cùng góp phần. Chưa có đối chứng OOF."),
    ]
    evidence = {
        "bce_increase":bce,"soft_dice_increase":soft,"signed_gap_increase":increase,"regional_gap_rows":route_rows,
        "confidence_count_increase":hc_counts,"confidence_per_pixel_increase":hc,"validation_fp_reduction":reduction_fp,
        "validation_fn_increase":new_fn,"route_fixed":gains,"route_new":burden,
        "assessments":[dict(hypothesis=k,state=s,evidence=v,limit=l) for k,s,v,l in diagnostics],
    }
    headline = table(["Giả thuyết","Đánh giá","Bằng chứng","Giới hạn"],diagnostics)
    regional = table(["Vùng","BCE Gap E1","BCE Gap C7 epoch 2","Mức thay đổi"],route_rows)
    return headline, regional, evidence


def export(book, rows, gap, history, e1, out):
    from .g4_train import save_json
    alpha = sensitivity(rows,history,e1)
    confidence = list(stat.confidence_rows(book))
    regions = list(stat.region_rows(book))
    transitions = list(stat.transition_rows(book))
    shift = list(stat.distribution_rows(book))
    residual = list(stat.residual_rows(book))
    require(pick(shift,kind="summary",split="train_full",group="all")["images"]==4442,
            "Full Train shift audit count differs")
    for row in (gap[0],gap[2],gap[12]):
        model = "E1" if not row["epoch"] else f"C7_epoch{row['epoch']}"
        for split in ("monitor","val"):
            global_bce = sum(r["bce_global_contribution"] for r in regions
                             if r["model"]==model and r["split"]==split and r["label"]=="all")
            require(abs(global_bce-row[f"{split}_bce"])<1e-5,"Regional BCE failed evaluation parity")
    for filename,data in (("loss_gap_decomposition",gap),("confidence_analysis",confidence),
                          ("regional_error_analysis",regions),("error_transitions",transitions),
                          ("distribution_shift",shift),("residual_statistics",residual),
                          ("residual_sensitivity",alpha),("residual_sensitivity_per_image",rows)):
        write_csv(out/f"{filename}.csv",data)
    root,regional,evidence = diagnose(gap,confidence,regions,transitions,shift,residual,alpha)
    fields=("model","epoch","monitor_loss","val_loss","signed_bce_gap","signed_soft_dice_gap","absolute_total_gap")
    loss_table=table(list(fields),[[r[k] for k in fields] for r in gap])
    (out/"G14_ROOT_CAUSE_ANALYSIS.md").write_text("# G14 — Phân tích nguyên nhân\n\n"+root+
                "\n\n## Phân rã BCE theo vùng đồng thuận và bất đồng\n\n"+regional+"\n",encoding="utf-8")
    c7 = pick(alpha,checkpoint_epoch=2,alpha=1.)
    half = pick(alpha,checkpoint_epoch=2,alpha=.5)
    base = pick(alpha,checkpoint_epoch=2,alpha=0.)
    capped_signal = any(r["passes_both_descriptive"] and r["val_dice"]>=base["val_dice"]
                        for r in alpha if 0<r["alpha"]<1)
    new_fn = evidence["validation_fn_increase"]
    bounded = ("**Residual có biên theo nhánh.** Dùng $\delta_r=\tau_r\tanh(u_r/\tau_r)$ với $r\\in\\{D,J\\}$ và "
               "khóa $\tau_r$ trước đánh giá. Kiểm tra trực tiếp đối chứng có cùng backbone, loss và quy tắc checkpoint. "
               f"Alpha 0,50 đổi Loss Gap từ {c7['loss_gap']:.5f} thành {half['loss_gap']:.5f}. "
               +("Có ít nhất một điểm alpha cố định giữ Dice ở mức E1 và đạt cả hai gap. " if capped_signal else
                 "Các điểm alpha trong lưới cố định chưa đồng thời giữ Dice ở mức E1 và đạt cả hai gap. ")+
               "Chi phí tham số gần như giữ nguyên. Giới hạn cứng có thể cản sửa lỗi đồng thuận lớn.")
    preservation = ("**Bảo toàn lỗi theo lớp và khoảng cách tới ngưỡng.** Trên pixel E1 đúng, tách nền/tổn thương "
                    "và đo penalty đổi dấu logit có margin. Ví dụ, với nhãn đúng $y$, phạt "
                    "$[m-(2y-1)z]_+^2$ tại những dự đoán E1 đúng, kèm đối chứng khớp trọng số. "
                    f"C7 thay đổi FN ròng {new_fn:+,} pixel trên Validation. "
                    "Giữ riêng chỉ tiêu FN/FP theo lớp và vùng. Chi phí huấn luyện thấp, nhưng penalty mạnh có thể làm giảm số lỗi sửa được.")
    oof = ("**Đối chứng expert out-of-fold trên Train nếu tiếp tục nghiên cứu.** Tạo logit từ chuyên gia chưa học trên ảnh đang dự đoán "
           "trong từng fold Train và giữ cùng kiến trúc DECF. So sánh với in-sample stacking theo bộ phát triển cố định. "
           "Chi phí cao vì phải huấn luyện lại expert theo fold. Mục đích là kiểm chứng vai trò của stacking đối với shift. Việc đánh giá "
           "cần tính đến khác biệt giữa expert của từng fold và expert cuối dùng để suy luận.")
    options = (bounded,preservation,oof) if capped_signal or new_fn<=0 else (preservation,bounded,oof)
    next_doc = "# G14 — Đề xuất DECF V2\n\n"+"\n\n".join(f"{i}. {line}" for i,line in enumerate(options,1))+(
        "\n\nCác hướng trên là giả thuyết theo dữ liệu G14. Cần duyệt một giao thức mới trước khi triển khai hoặc huấn luyện.\n")
    (out/"G14_DECF_V2_RECOMMENDATIONS.md").write_text(next_doc,encoding="utf-8")
    grid = table(["C7 epoch","Alpha","Monitor Loss","Val Loss","Val Dice","Val IoU","Val BF1","Loss Gap","Dice Gap",
                  "IoU Gap","Dice dưới 1%","Dice dưới 5%","Δ FP Val","Δ FN Val"],
                 [[r[k] for k in ("checkpoint_epoch","alpha","monitor_loss","val_loss","val_dice","val_iou","val_bf1_2px",
                      "loss_gap","dice_gap","iou_gap","val_under1_dice","val_under5_dice","val_fp_change","val_fn_change")] for r in alpha])
    conf = table(["Mô hình","Split","BCE","Brier","ECE top-label","Lỗi ≥ 0,90","Lỗi ≥ 0,95","Lỗi ≥ 0,99"],
                [(r["model"],r["split"],r["bce"],r["brier"],
                  pick(confidence,model=r["model"],split=r["split"],kind="ece",scope="top_all")["ece"],
                  *(r[f"wrong_ge{t}_pixels"] for t in (90,95,99))) for r in confidence
                  if r["kind"]=="outcome" and r["scope"]=="all"])
    d05 = table(["Split","Ảnh","FG pixel","Lỗi A","Lỗi B","Cùng sai","Bất đồng","Jaccard lỗi"],
                [[r[k] for k in ("split","images","lesion_prevalence","a_error_rate","b_error_rate","joint_error_rate",
                                 "disagreement_prevalence","error_jaccard")] for r in shift
                     if r["kind"]=="summary" and r["group"]=="all"])
    plot(out/"figures",gap,confidence,regions,transitions,shift,residual,alpha)
    final=["# G14 — Chẩn đoán DECF Full C7",
          "Hoàn tất D01–D07. Train-Monitor 512, Validation 749, audit lỗi expert trên toàn Train 4.442. "
          "Test khóa. Hai checkpoint EMA thực tế là epoch 2 và 12. Phân rã loss đủ 12 epoch dùng BCE đã log và Soft Dice = total − BCE. "
          "Đã kiểm tra parity với E1/C7, gồm kiểm tra TP/FP/FN/TN theo ảnh Validation ở epoch 2.",
          "## D01 — Loss Gap theo epoch",loss_table,
          "## D02 — Confidence và calibration",conf,
          "ECE dùng 15 bin đều nhau trên [0,1], có trọng số số pixel. Báo thêm phân tầng theo nhãn thật và xác suất foreground/background "
          "một-chống-còn-lại trong CSV. Tỷ lệ lỗi có cả mẫu số toàn vùng lẫn số pixel sai theo ngữ cảnh.",
          "## D03 — Đóng góp BCE theo vùng",regional,
          "Đóng góp là tổng BCE trong vùng chia cho tổng số pixel. BCE có điều kiện chia theo số pixel của vùng. "
          "Soft Dice lấy từ bộ đánh giá toàn ảnh ở D01.",
          "## D04 — Sửa lỗi và bảo toàn",f"C7 epoch 2 có FP giảm ròng {evidence['validation_fp_reduction']:,} và FN thay đổi ròng "
          f"{new_fn:+,} pixel trên lưới chuẩn Validation. Macro Dice là trung bình theo ảnh tại kích thước gốc. "
          "Xem bảng chuyển trạng thái để đọc mẫu số số đúng/sai ban đầu và đọc riêng lớp tổn thương.",
          "## D05 — Phân bố lỗi hai expert",d05,
          "## D06 — Residual", "Bảng residual lưu mean, |mean| theo độ lớn, độ lệch chuẩn, median có dấu và phân vị độ lớn. "
          "Phân vị ước lượng từ histogram bước 0,03125 logit. Max là số đo trực tiếp. Bảng ghi rõ số điểm ngoài biên histogram và thay đổi BCE theo nhóm được sửa hoặc phát sinh lỗi.",
          "## D07 — Độ nhạy theo alpha cố định",grid,
          "## Đánh giá sáu giả thuyết",root,
          "## Giới hạn", "Kết quả dùng một seed và cùng Validation đã dùng trong phát triển. Alpha là phép đo độ nhạy hậu nghiệm. "
          "Train-Monitor nằm trong dữ liệu huấn luyện của hai expert và DECF. Chưa có bằng chứng nhân quả về ảnh hưởng độc lập của từng nhánh hay stacking.",
          "Ba giả thuyết thiết kế V2 được xếp hạng trong G14_DECF_V2_RECOMMENDATIONS.md để thảo luận trước khi mở giai đoạn tiếp theo."]
    (out/"G14_FINAL_REPORT.md").write_text("\n\n".join(final)+"\n",encoding="utf-8")
    save_json(out/"diagnosis_summary.json",dict(**evidence,endpoints_replayed=True,checkpoints=[2,12],
              original_history_epochs=12,images={"monitor":512,"val":749,"train_full":4442},
              alphas=alpha,test_locked=True))
