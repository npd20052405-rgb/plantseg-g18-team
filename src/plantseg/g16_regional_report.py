"""Summarize G16 evidence and replay the locked E1 evaluator."""
from collections import defaultdict
import csv
import time

import numpy as np

from . import g16_regional_fusion as g16, g14_decf_statistics as stat
from .decf_ablation_reporting import write_csv
from .g7_boundary_report import table, paired_ci
from .g7_crps import require

G4 = g16.G4
METRICS = ("canonical_dice","canonical_iou","native_dice","native_iou","native_bf1_2px",
           "native_precision","native_recall","loss")


def replay(rows,baseline):
    checks = []
    for split,n in (("monitor",512),("val",749)):
        sample = [r for r in rows if r["split"]==split and r["method"]=="E1"]
        require(len(sample)==len({r["key"] for r in sample})==n,f"{split} replay row count mismatch")
        for key,field in (("loss","loss"),("native_dice","dice"),("native_iou","iou"),("native_bf1_2px","bf1_2px")):
            observed = float(np.mean([r[key] for r in sample]))
            expected = float(baseline[f"{split}_{field}"])
            checks.append(dict(split=split,metric=key,observed=observed,expected=expected,error=abs(observed-expected)))
            require(abs(observed-expected)<1e-5,f"E1 {split}/{key} evaluator mismatch ({observed} vs {expected})")
    return checks


def cohorts(r):
    yield r["split"]
    if r["split"]!="val":
        yield "train_full"


def summarize(rows,coverage):
    grouped,covered = defaultdict(list),defaultdict(list)
    for r in rows:
        for split in cohorts(r):
            for band in ("all",r["band"],*(("under5",) if r["lesion_fraction"]<.05 else ())):
                grouped[split,band,r["method"]].append(r)
    for r in coverage:
        for split in cohorts(r):
            for band in ("all",r["band"],*(("under5",) if r["lesion_fraction"]<.05 else ())):
                covered[split,band].append(r)
    summary,shift = [],[]
    for (split,band,method),items in grouped.items():
        fields = {k:float(np.mean([r[k] for r in items])) for k in METRICS}
        counts = {k:sum(r[k] for r in items) for k in ("fixed_fp","fixed_fn","new_fp","new_fn")}
        summary.append(dict(split=split,band=band,method=method,images=len(items),
                            **fields,**counts,net_fixed=counts["fixed_fp"]+counts["fixed_fn"]-counts["new_fp"]-counts["new_fn"]))
    for (split,band),items in covered.items():
        totals = {k:sum(r[k] for r in items) for k in coverage[0] if k not in ("key","split","lesion_fraction","band")}
        def ratio(num,denom):
            return stat.ratio(totals[num],totals[denom])
        shift.append(dict(split=split,band=band,images=len(items),**totals,
            image_share=len(items)/len(covered[split,"all"]),
            regions_mean=totals["n_regions"]/len(items),
            regions_median=float(np.median([r["n_regions"] for r in items])),
            regions_p90=float(np.quantile([r["n_regions"] for r in items],.90)),
            candidate_fraction=ratio("candidate_pixels","pixels"),
            beneficial_fraction=ratio("beneficial_regions","n_regions"),joint_error_rate=ratio("joint_errors","pixels"),
            a_error_rate=ratio("error_a","pixels"),b_error_rate=ratio("error_b","pixels"),
            expert_error_jaccard=ratio("joint_errors","union_errors"),foreground_fraction=ratio("foreground_pixels","pixels"),
            normalized_outside_fp=ratio("outside_fp","e1_fp"),normalized_outside_fn=ratio("outside_fn","e1_fn"),
            outside_error_fraction=stat.ratio(totals["outside_fp"]+totals["outside_fn"],totals["e1_error_pixels"]),
            component_coverage=ratio("covered_components","components"),
            tiny_component_coverage=ratio("covered_tiny_components","tiny_components")))
    return summary,shift


def region_statistics(path, shift):
    areas = defaultdict(list)
    with path.open(encoding="utf-8",newline="") as handle:
        for row in csv.DictReader(handle):
            for s in cohorts(row):
                areas[s].append(int(float(row["area"])))
    data = []
    for row in shift:
        if row["band"]!="all":
            continue
        sizes = np.array(areas[row["split"]])
        require(len(sizes)==row["n_regions"],"Regional statistics count mismatch")
        if not len(sizes):
            data.append(dict(row))
            continue
        data.append(dict(**row,area_median=float(np.median(sizes)),area_p90=float(np.quantile(sizes,.90)),
            area_p99=float(np.quantile(sizes,.99)),area_max=int(sizes.max()),
            area_le4=int((sizes<=4).sum()),area_5_to_16=int(((sizes>4)&(sizes<=16)).sum()),
            area_17_to_64=int(((sizes>16)&(sizes<=64)).sum()),area_gt64=int((sizes>64).sum())))
    return data


def discrimination(histogram):
    data = []
    for split,action,desc in [*histogram,*(("train_full",a,d) for s,a,d in histogram if s=="monitor")]:
        bins = (histogram["monitor",action,desc]+histogram["train_other",action,desc]
                if split=="train_full" else histogram[split,action,desc])
        neg,pos = bins
        auc = stat.ratio(float(pos @ (np.cumsum(neg)-neg/2)),int(neg.sum())*int(pos.sum()))
        data.append(dict(split=split,action=action,descriptor=desc,helpful=int(pos.sum()),harmful=int(neg.sum()),
                         binned_univariate_auc=auc,separation=abs(auc-.5) if auc is not None else None))
    return data


def compare_historical():
    g15 = g16.g14.READ(g16.ROOT/"reports/g15_bc_decf/evaluation_summary.json")
    return [dict(model=label,epoch=r["epoch"],native_dice=r["val_dice"],native_iou=r["val_iou"],
                 native_bf1_2px=r["val_bf1_2px"],loss_gap=r["loss_gap"],dice_gap=r["dice_gap"],category=category)
            for label,r,category in (("C7 (G13)",g15["references"]["C7"],"unrestricted"),
                ("C7 × alpha 0.25 (G14)",g15["references"]["G14_a025"],"retrospective"),
                ("BC-DECF (G15)",g15["checkpoints"]["unconstrained"],"unrestricted"))]


def export(out,rows,coverage,hist,baseline,started):
    verification = replay(rows,baseline)
    summary,shift = summarize(rows,coverage)
    areas = region_statistics(out/"G16_REGION_RECORDS.csv",shift)
    descriptor = discrimination(hist)
    history = compare_historical()
    index = {(r["split"],r["band"],r["method"]):r for r in summary}
    for row in shift:
        split,band = row["split"],row["band"]
        base = index[split,band,"E1"]
        for method in ("local_oracle","overlap_oracle"):
            ref = index[split,band,method]
            row.update({f"{method}_delta_{k}":ref[k]-base[k] for k in
                        ("canonical_dice","canonical_iou","native_dice","native_iou")})
            row.update({f"{method}_{k}":ref[k] for k in ("fixed_fp","fixed_fn","new_fp","new_fn")})
    pair = {m:{r["key"]:r for r in rows if r["split"]=="val" and r["method"]==m} for m in g16.METHODS}
    ci_rows = []
    for lhs,rhs in (("local_oracle","E1"),("overlap_oracle","E1"),("overlap_oracle","local_oracle")):
        for metric in ("canonical_dice","canonical_iou","native_dice","native_iou","native_bf1_2px"):
            diff = np.array([r[metric]-pair[rhs][k][metric] for k,r in pair[lhs].items()])
            low,high = paired_ci(diff)
            ci_rows.append(dict(lhs=lhs,rhs=rhs,metric=metric,delta=float(diff.mean()),low=low,high=high))
    for name,data in (("G16_ORACLE_COMPARISON",[*summary,*history]),("G16_REGION_STATISTICS",areas),
        ("G16_ERROR_COVERAGE",shift),("G16_TRAIN_VAL_SHIFT",shift),("G16_PER_IMAGE_RESULTS",rows),
        ("G16_PER_IMAGE_COVERAGE",coverage),("G16_E1_REPLAY",verification),("G16_DESCRIPTOR_ANALYSIS",descriptor),
        ("G16_PAIRED_CI",ci_rows)):
        write_csv(out/f"{name}.csv",data)

    display_rows = [index["val","all",m] for m in g16.METHODS]
    e1,a,b,pixel = display_rows
    targets = {"native_dice":.7661,"native_iou":.6572}
    a_reaches = all(a[k]>=v for k,v in targets.items())
    b_reaches = all(b[k]>=v for k,v in targets.items())
    a_status = "GO" if a_reaches else "BORDERLINE" if any(a[k]>e1[k] for k in targets) else "NO-GO"
    b_status = "GO" if b_reaches and all(b[k]>a[k] for k in targets) else "BORDERLINE" if any(b[k]>a[k] for k in targets) else "NO-GO"
    decision = { "track_a":a_status,"track_b":b_status }
    fractions = {r["method"]:{k:stat.ratio(v-e1[k],r[k]-e1[k]) if r[k]>e1[k] else None
                              for k,v in targets.items()} for r in (a,b)}
    gap_fields = ("split","images","regions_mean","regions_median","regions_p90","area_median","area_p90",
                  "candidate_fraction","beneficial_fraction","outside_error_fraction","component_coverage","joint_error_rate")
    comparison_fields = ("method","canonical_dice","canonical_iou","native_dice","native_iou","native_bf1_2px",
                         "fixed_fp","fixed_fn","new_fp","new_fn")
    text = ["# G16 — Khả thi hợp nhất theo vùng",
        f"Hoàn tất kiểm toán CPU trên 5.191 ảnh. Track A {a_status}. Track B {b_status}. Test khóa.",
        "Khóa benchmark, 512 Monitor và hai cache EMA đã xác minh. Sai lệch replay E1 lớn nhất "
        f"{max(r['error'] for r in verification):.9g}. Không cập nhật trọng số.",
        "## Kết quả Validation",
        table(list(comparison_fields),[[r[k] for k in comparison_fields] for r in display_rows]),
        "Tối ưu Dice trên lưới 512 cho từng ảnh. Cả local lẫn overlap đều chọn logit thật của một trong ba hành động "
        "trong từng vùng. Kết quả native áp dụng các hành động đó rồi nội suy logit. "
        "Pixel oracle chỉ thay các pixel bất đồng mà E1 dự đoán sai. Đây là mốc lý tưởng canonical cùng phạm vi, "
        "còn kết quả native là replay và phụ thuộc nội suy.",
        "## Headroom so với E1",
        table(["Oracle","Δ Dice canonical","Δ IoU canonical","Δ Dice native","Δ IoU native",
               "Tỷ lệ headroom cần đạt Dice","Tỷ lệ headroom cần đạt IoU"],
            [(r["method"],*(r[k]-e1[k] for k in ("canonical_dice","canonical_iou","native_dice","native_iou")),
              *fractions[r["method"]].values()) for r in (a,b,pixel) if r["method"] in fractions]),
        "Tỷ lệ headroom là chênh lệch từ E1 tới mục tiêu chia cho chênh lệch E1 tới oracle trong phép replay native.",
        "## Phân bố vùng, phạm vi lỗi và dịch chuyển split",
        table(list(gap_fields),[[r.get(k) for k in gap_fields] for r in areas]),
        "Joint error chỉ xuất hiện ở vùng đồng thuận theo định nghĩa. Kiểm tra toàn tập ghi nhận "
        f"{sum(r['joint_errors_inside'] for r in coverage)} joint errors nằm trong ứng viên. "
        "So sánh Monitor và toàn Train với Validation mang tính mô tả. Chưa có dữ liệu OOF để tách ảnh hưởng stacking.",
        table(["Split","Δ Dice native local","Δ IoU native local","Δ Dice native overlap","Δ IoU native overlap"],
              [[r[k] for k in ("split","local_oracle_delta_native_dice","local_oracle_delta_native_iou",
                               "overlap_oracle_delta_native_dice","overlap_oracle_delta_native_iou")]
               for r in shift if r["band"]=="all"]),
        "## Tổn thương nhỏ trên Validation",
        table(["Nhóm","Oracle","N","Dice native","IoU native","FP sửa","FN sửa","FP mới","FN mới"],
              [[r[k] for k in ("band","method","images","native_dice","native_iou","fixed_fp","fixed_fn","new_fp","new_fn")]
               for r in summary if r["split"]=="val" and r["band"] in ("under1","under5")]),
        "## Khả năng phân biệt bằng descriptor",
        table(["Hành động","Descriptor","Vùng có lợi","Vùng gây hại","AUC theo histogram"],
               [[r[k] for k in ("action","descriptor","helpful","harmful","binned_univariate_auc")]
                for r in sorted((r for r in descriptor if r["split"]=="val" and r["separation"] is not None),
                                key=lambda r:r["separation"],reverse=True)[:8]]),
        "AUC một biến từ 128 bin, loại hòa, quy ước giá trị descriptor tăng dự báo hành động có lợi. "
        "AUC dưới 0,5 biểu thị chiều nghịch. Đây là phép mô tả hồi cứu theo vùng, chưa có classifier hoặc kiểm chứng ngoài mẫu.",
        "## Đối chiếu lịch sử",
        table(["Mốc","Epoch","Dice","IoU","BF1","Loss Gap","Dice Gap","Loại"],
              [[r[k] for k in ("model","epoch","native_dice","native_iou","native_bf1_2px","loss_gap","dice_gap","category")] for r in history]),
        "## Giao thức đề xuất nếu mở G17",
        "Chia folds ở Train theo nhóm ảnh để sinh logits và nhãn lợi ích ở các ảnh expert của fold chưa từng học. "
        "Khóa construction, descriptor, quy tắc gán nhãn và E1 trước khi fit meta-selector. Dùng Train-Monitor để theo dõi, "
        "Validation để đánh giá giao thức đã khóa. Đối chiếu E1, selector vùng và selector vùng có tiêu chí overlap trên cùng đầu vào. "
        "Đo riêng tổn thương nhỏ, lỗi mới và chi phí. Oracle dùng GT nên các gap của oracle không dùng để xét checkpoint.",
        "Track A tối đa số pixel đúng trong từng vùng, nên có thể ưu tiên nền nhiều pixel trong một vùng hỗn hợp. "
        "Track B tối ưu Dice theo ảnh ở 512², phụ thuộc vào số TP và diện tích dự đoán do GT cung cấp. "
        "Nội suy logit ở kích thước gốc có thể lan qua ranh giới vùng. Cả hai chỉ đo trần của không gian hành động canonical tương ứng.",
        f"Thời gian worker {time.perf_counter()-started:.1f} giây."]
    (out/"G16_FINAL_REPORT.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")
    G4.save_json(out/"summary.json",dict(decision=decision,validation=display_rows,e1_replay=verification,
        headroom_required=fractions,seconds=time.perf_counter()-started,test_locked=True))
