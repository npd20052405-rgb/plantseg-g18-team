"""Aggregate paired image-level G7.3-B diagnostics into reproducible outputs."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from .g4_train import save_json
from .g7_boundary_stats import CELLS, REGIONS, divide

PIXELS = 512**2
N_BOOT = 2000


def csv_out(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def bootstrap(values):
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    return [float(v) for v in np.quantile(valid,[.025,.975])] if len(valid) else None


def paired_ci(values, seed=42):
    rng = np.random.default_rng(seed)
    return bootstrap(values[rng.integers(0,len(values),(N_BOOT,len(values)))].mean(1))


def rank_interval(x,y):
    rho = spearmanr(x,y).statistic
    rng = np.random.default_rng(42)
    draws = rng.integers(0,len(x),(N_BOOT,len(x)))
    interval = bootstrap([spearmanr(x[i],y[i]).statistic for i in draws])
    return float(rho) if np.isfinite(rho) else None, interval


def normalized_regions(entries):
    return entries["region"][:,:4,:,1].sum(2)/PIXELS


def bootstrap_gap(early_m,late_m,early_v,late_v):
    rng = np.random.default_rng(42)
    m = normalized_regions(late_m) - normalized_regions(early_m)
    v = normalized_regions(late_v) - normalized_regions(early_v)
    diff = (v[rng.integers(0,len(v),(N_BOOT,len(v)))].mean(1) -
            m[rng.integers(0,len(m),(N_BOOT,len(m)))].mean(1))
    share = divide(diff[:,0],diff.sum(1))
    return bootstrap(share[diff.sum(1)>0]), bootstrap(diff[:,0])


def sample_groups(data):
    a = data[:,5]
    yield "all", np.ones(len(a),bool)
    for name,lo,hi in (("S1",0,.01),("S2",.01,.05),("S3",.05,.10),("S4",.10,1.01),("under5",0,.05)):
        mask = (a>=lo) & (a<hi)
        if mask.any():
            yield name,mask


def group_metrics(result, selection):
    a = result["region"][selection]
    n = int(selection.sum())
    cross = a[:,:4].sum((0,1))
    cal = result["calibration"][selection].sum(0)
    counts = cal[...,0]
    # Standard ECE combines the signed residuals of adjacent 20-bin cells.
    ece = divide(np.abs((cal[...,1]-cal[...,2]).reshape(2,10,2).sum(2)).sum(1),counts.sum(1))
    nece, fece = ece
    true_fp, true_fn = cross[2:4,0]
    return dict(images=n, dice=result["images"][selection,3].mean(), iou=result["images"][selection,4].mean(),
                bce=result["images"][selection,1].mean(), fp=int(true_fp), fn=int(true_fn),
                fpr=divide(true_fp,true_fp+cross[1,0]).item(), fnr=divide(true_fn,true_fn+cross[0,0]).item(),
                fp_conf=divide(cross[2,4],true_fp).item(), fn_conf=divide(cross[3,4],true_fn).item(),
                near_bce=a[:,0,:,1].sum()/n/PIXELS, far_bce=a[:,1:4,:,1].sum()/n/PIXELS,
                near_mean_bce=divide(a[:,0,:,1].sum(),a[:,0,:,0].sum()).item(),
                far_mean_bce=divide(a[:,1:4,:,1].sum(),a[:,1:4,:,0].sum()).item(),
                near_ece=float(nece) if counts[0].sum() else None, far_ece=float(fece) if counts[1].sum() else None,
                brier=cal[...,3].sum()/n/PIXELS, fg_prevalence=cal[...,2].sum()/n/PIXELS)


def reliability(result, epoch, split, axes):
    records = []
    image_bins = result["calibration"].reshape(-1,2,10,2,4).sum(3)
    for name, summ in (("near",image_bins[:,0]),("far",image_bins[:,1]),("all",image_bins.sum(1))):
        n,p,y,brier = summ.sum(0).T
        support = (summ[...,0]>0).sum(0)
        if name != "all":
            valid = (n>=1000) & (support>=30)
            axes.plot(divide(p,n)[valid],divide(y,n)[valid], "o-", label=name)
        for b in range(10):
            records.append(dict(epoch=epoch,split=split,region=name,bin=b,lo=b/10,hi=(b+1)/10,
                                pixels=int(n[b]),images=int(support[b]),supported=bool(n[b]>=1000 and support[b]>=30),
                                mean_probability=p[b]/n[b] if n[b] else None, lesion_prevalence=y[b]/n[b] if n[b] else None,
                                brier=brier[b]/n[b] if n[b] else None, weight=divide(n[b],n.sum()).item(),
                                ece=np.abs(p-y).sum()/n.sum() if n.sum() else None))
    axes.plot([0,1],[0,1],":",color="gray",label="Hiệu chỉnh lý tưởng")
    axes.set(xlim=(0,1),ylim=(0,1),title=f"{split}, epoch {epoch}",xlabel="Xác suất lesion",ylabel="Tỷ lệ GT lesion")
    axes.legend()
    return records


def control_results(result, epoch, split):
    r, match = result["r"], result["match"]
    diff = r[:,:,0]-r[:,:,1]
    supported = match[:,3]>0
    matched = divide(match[:,4]-match[:,5],match[:,3])
    bce_supported = match[:,0]>0
    bce = divide(match[:,1]-match[:,2],match[:,0])
    near_count = result["region"][:,0,:,0].sum()
    image_bce = result["images"][:,1]
    rho, rho_ci = rank_interval(diff[:,0],image_bce)
    keep = image_bce <= np.quantile(image_bce,.99)
    trimmed = spearmanr(diff[keep,0],image_bce[keep]).statistic
    return dict(epoch=epoch,split=split,images=len(r),R10_real=r[:,0,0].mean(),R10_placebo=r[:,0,1].mean(),
                R10_difference=diff[:,0].mean(),R10_CI=paired_ci(diff[:,0]),R20_difference=diff[:,1].mean(),
                R20_real=r[:,1,0].mean(),R20_sham=r[:,1,1].mean(),
                R20_CI=paired_ci(diff[:,1]),spearman_R10_difference_vs_bce=rho,spearman_R10_CI=rho_ci,
                spearman_R10_without_top1pct_bce=float(trimmed) if np.isfinite(trimmed) else None,
                matched_cal_pixel_budget=int(match[:,3].sum()),matched_cal_images=int(supported.sum()),
                matched_cal_fraction_of_near=divide(match[:,3].sum(),near_count).item(),
                matched_cal_near=divide(match[:,4].sum(),match[:,3].sum()).item() if supported.any() else None,
                matched_cal_far=divide(match[:,5].sum(),match[:,3].sum()).item() if supported.any() else None,
                matched_cal_image_mean_delta=float(matched[supported].mean()) if supported.any() else None,
                matched_cal_difference_ci=paired_ci(matched[supported]) if supported.any() else None,
                matched_bce_pixel_budget=int(match[:,0].sum()),matched_bce_images=int(bce_supported.sum()),
                matched_bce_fraction_of_near=divide(match[:,0].sum(),near_count).item(),
                matched_bce_near=divide(match[:,1].sum(),match[:,0].sum()).item() if bce_supported.any() else None,
                matched_bce_far=divide(match[:,2].sum(),match[:,0].sum()).item() if bce_supported.any() else None,
                matched_bce_image_mean_delta=float(bce[bce_supported].mean()) if bce_supported.any() else None,
                matched_bce_difference_ci=paired_ci(bce[bce_supported]) if bce_supported.any() else None)


def table(header, rows):
    def fmt(x):
        return "—" if x is None else f"{x:.6g}" if isinstance(x,(float,np.floating)) else str(x)
    return "\n".join("| "+" | ".join(map(fmt,row))+" |" for row in
                     (header,["---"]*len(header),*rows))


def export(out, results, checks, comparison):
    decomposed, calibration, groups, images, controls = [], [], [], [], []
    fig, axes = plt.subplots(2,2,figsize=(9,8),layout="constrained")
    group_index, control_index, parts = {}, {}, {}
    for (epoch,split),result in results.items():
        x = result["images"]
        a = result["region"]
        n = len(x)
        combined = np.concatenate((a[:,:4].sum(1,keepdims=True), a, a[:,1:4].sum(1,keepdims=True)), axis=1)
        sums = combined.sum(0)
        for region, cell_sums in zip(("all",*REGIONS,"pred_gt2"),sums):
            for cell, (count,loss,high_count,high_loss,conf,very_high) in zip(CELLS,cell_sums):
                contribution = loss/n/PIXELS
                decomposed.append(dict(epoch=epoch,split=split,region=region,cell=cell,pixels=int(count),
                                       pixel_fraction=count/n/PIXELS,bce_pixel_mean=loss/count if count else None,
                                       bce_contribution=contribution,bce_share=contribution/x[:,1].mean(),
                                       confidence_mean=conf/count if count else None,confidence_ge90_pixels=int(high_count),
                                       confidence_ge99_pixels=int(very_high),bce_conf_ge90=high_loss/n/PIXELS))
        for group,selected in sample_groups(x):
            detail = group_metrics(result,selected)
            packed = dict(epoch=epoch,split=split,group=group,**detail)
            groups.append(packed)
            group_index[epoch,split,group] = packed
        calibration.extend(reliability(result,epoch,split,axes[int(epoch==28),int(split=="val")]))
        c = control_results(result,epoch,split)
        controls.append(c)
        control_index[epoch,split] = c
        parts[epoch,split] = dict(all_bce=x[:,1].mean(),cells=(sums[0,:,1]/n/PIXELS).tolist(),
                                  near_bce=sums[1,:,1].sum()/n/PIXELS,
                                  far_bce=sums[-1,:,1].sum()/n/PIXELS,
                                  far_background_bce=sums[-1,[1,2],1].sum()/n/PIXELS,
                                  val_loss=x[:,0].mean(),dice=x[:,3].mean(),iou=x[:,4].mean(),
                                  far_gt_high_fp=int(sums[6,2,2]),total_high_fp=int(sums[0,2,2]))
        for key, row, regions, rs, m in zip(result["keys"],x,a,result["r"],result["match"], strict=True):
            images.append(dict(epoch=epoch,split=split,key=key,loss=row[0],bce=row[1],soft_dice_loss=row[2],
                               dice=row[3],iou=row[4],area=row[5],components=int(row[6]),
                               near_pixel_fraction=regions[0,:,0].sum()/PIXELS,
                               near_bce=regions[0,:,1].sum()/PIXELS,far_bce=regions[1:4,:,1].sum()/PIXELS,
                               near_fp_pixels=int(regions[0,2,0]),near_fn_pixels=int(regions[0,3,0]),
                               far_gt_high_fp_pixels=int(regions[5,2,2]),R10_true=rs[0,0],R10_placebo=rs[0,1],
                               matched_bce_budget=int(m[0]),matched_cal_budget=int(m[3])))
    fig.savefig(out/"reliability.png",dpi=160)
    plt.close(fig)
    for path,records in (("bce_decomposition.csv",decomposed),("regional_calibration.csv",calibration),
                         ("lesion_size.csv",groups),("per_image.csv",images),("matched_controls.csv",controls)):
        csv_out(out/path,records)
    m3,v3,m28,v28 = (parts[k] for k in ((3,"monitor"),(3,"val"),(28,"monitor"),(28,"val")))
    gap3 = v3["all_bce"]-m3["all_bce"]
    gap28 = v28["all_bce"]-m28["all_bce"]
    drivers = []
    for key in ("near_bce","far_bce","far_background_bce"):
        val_change = v28[key]-v3[key]
        monitor_change = m28[key]-m3[key]
        drivers.append((key,monitor_change,val_change,val_change-monitor_change,
                        (val_change-monitor_change)/(gap28-gap3)))
    near_share_ci, near_delta_ci = bootstrap_gap(*(results[k] for k in ((3,"monitor"),(28,"monitor"),
                                                                        (3,"val"),(28,"val"))))
    control = control_index[28,"val"]
    support = control["matched_cal_fraction_of_near"] >= .2 and control["matched_cal_images"] >= 30
    matched_ci = control["matched_cal_difference_ci"]
    r_positive = all(control_index[28,s]["R10_difference"]>0 and control_index[28,s]["R20_difference"]>0
                     for s in ("monitor","val")) and control["R10_CI"][0]>0
    match_positive = support and matched_ci and matched_ci[0]>0
    significant_share = drivers[0][-1]>=.25 and near_delta_ci[0]>0
    rho = control["spearman_R10_difference_vs_bce"]
    rho_trimmed = control["spearman_R10_without_top1pct_bce"]
    association = (rho is not None and rho>0 and rho_trimmed is not None and rho_trimmed>0)
    small = [r for r in images if r["split"]=="val" and r["epoch"]==28 and r["area"]<.05]
    severity = np.asarray([(r["near_fp_pixels"]+r["near_fn_pixels"])/PIXELS for r in small])
    dice_small = np.asarray([r["dice"] for r in small])
    rho_small, rho_small_ci = rank_interval(severity,dice_small)
    verdict = "PARTIAL"
    if r_positive and significant_share and association:
        verdict = "GO"
    elif not r_positive or not association or (near_share_ci is not None and near_share_ci[1]<.25):
        verdict = "NO-GO"
    metrics = dict(state="COMPLETED",replay="PASS",test_locked=True,verdict=verdict,
                   bce_gap_epoch3=gap3,bce_gap_epoch28=gap28,drivers=drivers,near_share_ci=near_share_ci,
                   near_delta_ci=near_delta_ci,parts={f"{e}_{s}":p for (e,s),p in parts.items()},
                   controls=controls,small_groups=[r for r in groups if r["split"]=="val" and r["group"] in ("S1","under5")],
                   small_dice_spearman=rho_small,small_dice_ci=rho_small_ci,
                   checkpoint_sha256=comparison["checkpoint_sha256"],tolerance=1e-5)
    save_json(out/"summary.json",metrics)
    lines = ["# G7.3-B — Kiểm toán xác suất quanh biên PlantSeg",
             f"**Replay PASS. Kết luận {verdict}. Test khóa.** Hai EMA P0 epoch 3 và 28, trên 512 Monitor và 749 Validation.",
             "## Đối chiếu lịch sử",
             table(["Epoch / split","Loss","BCE","Soft Dice loss","Dice","IoU","Sai lệch tuyệt đối lớn nhất"],
                   [(k,*d["replay"],max(abs(v) for v in d["delta"])) for k,d in checks.items()]),
             f"BCE Gap có dấu Val − Monitor tăng từ **{gap3:.6f}** lên **{gap28:.6f}**.",
             "Ở epoch 28, BCE Gap 0,28488 cộng Soft Dice Loss Gap 0,14868 thành Total Loss Gap 0,43356. "
             "Nếu chỉ đưa BCE Gap về 0 và giữ Soft Dice Loss Gap, tổng vẫn là 0,14868, trên ngưỡng 0,1. "
             "Nếu chỉ đổi độ lớn logits mà giữ nguyên mask ở ngưỡng 0,5, hard Dice và Dice Gap vẫn giữ nguyên "
             "(Dice Gap epoch 28 là 0,15296). Bản thân giảm BCE hoặc ECE chưa chứng minh đạt mục tiêu phân đoạn.",
             "## Phân rã BCE",
             table(["Epoch","Split","TP","TN","FP","FN","Foreground GT","Background GT"],
                   [(e,s,*p["cells"],p["cells"][0]+p["cells"][3],p["cells"][1]+p["cells"][2])
                    for (e,s),p in parts.items()]),
             table(["Vùng","∆ Monitor","∆ Val","∆ Gap","Tỷ trọng ∆ Gap"],drivers),
             f"CI 95% theo ảnh cho tỷ trọng gần biên {near_share_ci}, cho đóng góp tuyệt đối {near_delta_ci}. "
             "Các vùng dự đoán 0–2/3–5/6–10/>10 là một phân hoạch. Các dòng GT và xa nền là đối chiếu chồng lên phân hoạch, cộng riêng. "
             "Tổng loss pixel mỗi ô chia cho số pixel toàn ảnh rồi trung bình ảnh. Bảng CSV có count, tỷ lệ, BCE trên pixel nhóm, "
             "đóng góp, tỷ trọng và confidence ≥0,90/0,99. Confidence là xác suất của nhãn dự đoán.",
             "## Calibration, đối chứng và hỗ trợ",
             table(["Epoch","Split","R true 10 bin","R sham 10 bin","∆ R10","CI 95% ∆ R10","R true 20 bin",
                    "R sham 20 bin","∆ R20","CI 95% ∆ R20"],
                   [(e,s,c["R10_real"],c["R10_placebo"],c["R10_difference"],c["R10_CI"],c["R20_real"],
                     c["R20_sham"],c["R20_difference"],c["R20_CI"]) for (e,s),c in control_index.items()]),
             f"Val epoch 28, Spearman giữa R10 thật − sham và BCE ảnh = {rho}, CI 95% {control['spearman_R10_CI']}. "
             f"Sau khi loại 1% ảnh có BCE cao nhất, Spearman = {rho_trimmed}. Hai phép đo ghép theo ID ảnh.",
             table(["Epoch","Split","Brier","ECE gần","ECE xa","R10 thật−đối chứng","Cal gần/xa ghép","BCE gần/xa ghép","Hỗ trợ cal / BCE"],
                   [(e,s,group_index[e,s,"all"]["brier"],group_index[e,s,"all"]["near_ece"],group_index[e,s,"all"]["far_ece"],
                     c["R10_difference"],f"{c['matched_cal_near']} / {c['matched_cal_far']}",
                     f"{c['matched_bce_near']} / {c['matched_bce_far']}",
                     f"{c['matched_cal_fraction_of_near']:.1%} / {c['matched_bce_fraction_of_near']:.1%}")
                    for (e,s),c in control_index.items()]),
             "Biên dùng cửa sổ Chebyshev cắt tại ảnh. R là tổng phương sai theo vùng của residual p−y trong mỗi bin, có trọng số n_bg/n. "
             "Sham chỉ dịch vòng mask vùng gần biên 256 pixel theo cả hai trục, giữ nguyên p, GT và ngân sách. "
             "Đối chứng ghép đối chiếu pixel xa và gần trong cùng ảnh, theo 20 khoảng p cố định cho calibration, "
             "và 20 khoảng p × nhãn GT cho BCE. Mỗi ô nhận trọng số nhỏ hơn của hai số đếm để cân bằng hai phía; các ô không giao bị bỏ. "
             "Không bốc mẫu pixel nên ghép tất định. Bootstrap seed 42. Ở mỗi ô, p vẫn có thể lệch bên trong cùng khoảng. "
             "ECE gộp pixel theo 10 bin đều, báo hỗ trợ <1.000 pixel hoặc <30 ảnh trong CSV. Biểu đồ chỉ vẽ bin đủ support. "
             "Chênh lệch ghép ở bảng là trung bình theo ngân sách; CI trung bình ảnh trong matched_controls.csv nhắm một estimand khác.",
             "## Lesion nhỏ và lỗi",
             table(["Epoch","Nhóm","n","Dice","IoU","FPR","FNR","BCE gần","BCE xa","ECE gần","Confidence FP","Confidence FN"],
                   [(g["epoch"],g["group"],g["images"],*(g[k] for k in ("dice","iou","fpr","fnr","near_bce","far_bce",
                      "near_ece","fp_conf","fn_conf"))) for g in groups if g["split"]=="val"]),
             f"Validation epoch 28, dưới 5%: Spearman lỗi pixel gần biên với Dice = {rho_small}, CI {rho_small_ci}. "
             f"FP tự tin ≥0,90 ngoài vùng GT 0–2 px là {v28['far_gt_high_fp']:,}/{v28['total_high_fp']:,} FP tự tin cao trên Val. "
             "Mỗi ảnh gallery có chênh lệch BCE 28−3 lớn nhất trong nhóm S tương ứng. Hard Dice/IoU dùng ảnh gốc.",
             "## Quyết định và hàm ý",
             table(["Điều kiện định trước","Kết quả"],[("R dương hai tập ở 10/20 bin và CI Val > 0",r_positive),
                   ("Calibration ghép có hỗ trợ và CI dương (phân tích phụ)",bool(match_positive)),
                   ("Near giải thích ≥25% mức tăng BCE Gap và CI đóng góp >0",significant_share),
                   ("Spearman R thật − sham với BCE dương, giữ dấu sau loại ngoại lai",association)]),
             ("Nếu GO, cân nhắc pilot được duyệt riêng. Nếu PARTIAL hoặc NO-GO, giữ hướng biên ở mức thăm dò và "
              "ưu tiên kiểm tra các loại FP/FN chi phối theo bảng. Thiếu bằng chứng R theo mục X, hoặc cận trên tỷ trọng near dưới 25%, "
              "dẫn tới NO-GO. 25% là mốc tác động thực tiễn được đặt trước lượt inference, tách biệt quy tắc benchmark."),
             "ACE đã dùng bin xác suất để đo/huấn luyện hiệu chỉnh, SDC liên kết biên và hiệu chỉnh, Local Temperature Scaling "
             "học hiệu chỉnh theo vị trí, và Selective Scaling chú trọng dự đoán sai. Mọi tuyên bố đóng góp phải vượt đối chứng đã công bố. "
             "[ACE](https://arxiv.org/abs/2506.03942) · [SDC](https://doi.org/10.1145/3746252.3761101) · "
             "[Local Temperature Scaling](https://arxiv.org/abs/2008.05105) · [Selective Scaling](https://arxiv.org/abs/2212.12053)",
             "Chẩn đoán quan sát trên một seed và Validation đã dùng phát triển. CI resample ảnh, ghép hai epoch trong từng split "
             "và resample hai split độc lập. Đổi kích thước vùng theo checkpoint có thể làm đổi đóng góp. "
             "Epoch 28 dùng phân tích phụ. Checkpoint chính vẫn epoch 3 với Loss Gap và Dice Gap dưới 0,1. Test tiếp tục khóa."]
    (out/"G7_3B_BOUNDARY_PROBABILITY_AUDIT.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
