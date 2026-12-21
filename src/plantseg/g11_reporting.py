"""Summarize G11 per-image replay, paired statistics and decision gates."""
from collections import defaultdict

import numpy as np

from . import g11_complementarity as g11
from .g7_boundary_report import csv_out, paired_ci, table

METRICS = ("dice", "iou", "miou", "bf1_2px", "precision", "recall")
COUNTS = ("tp", "fp", "fn", "tn")
ERRORS = ("fp_bce", "fn_bce", "fp_far_bce", "fn_far_bce", "fp_high_far", "fn_high_far")
TRANSITIONS = ("fixed_fn", "fixed_fp", "new_fn", "new_fp")


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def totals(rows, fields):
    return {key: sum(r[key] for r in rows) for key in fields}


def in_group(row, group):
    low, high = g11.GROUPS[group]
    return low <= row["lesion_fraction"] < high


def rate(n, d):
    return n/d if d else None


def summarize(images, losses, cost, caches):
    grouped = defaultdict(list)
    for r in images:
        grouped[r["split"], r["model"]].append(r)
    comparisons, subgroups = [], []
    for code in (*g11.MODELS, *g11.ENSEMBLES):
        members = g11.ENSEMBLES.get(code, (code,))
        row = {"model": code, "members": " + ".join(members)}
        for split, prefix, n in (("val", "val", 749), ("monitor", "monitor", 512)):
            selected = grouped[split, code]
            g11.require(len(selected) == len({r["key"] for r in selected}) == n,
                        f"{code}/{split}: duplicate or missing ID")
            row.update({f"{prefix}_{k}": v for k, v in losses[split][code].items()})
            for metric in METRICS:
                row[f"{prefix}_{metric}"] = mean(selected, metric)
            for group in g11.GROUPS:
                items = [r for r in selected if in_group(r, group)]
                if not items:
                    continue
                counts = totals(items, COUNTS)
                tp, fp, fn, tn = (counts[k] for k in COUNTS)
                stats = {"model": code, "split": split, "group": group, "n": len(items),
                         **{metric: mean(items, metric) for metric in METRICS}, **counts,
                         "fpr": rate(fp, fp+tn), "fnr": rate(fn, fn+tp),
                         **totals(items, ("components", "missed", "fp_high_far", "fn_high_far")),
                         **{k: mean(items, k) for k in ERRORS if k.endswith("bce")}}
                subgroups.append(stats)
                if group == "all":
                    for field in ("fpr","fnr","components","missed", *ERRORS):
                        row[f"{prefix}_{field}"] = stats[field]
        for metric in ("loss","dice","iou"):
            row[f"{metric}_gap"] = abs(row[f"monitor_{metric}"] - row[f"val_{metric}"])
        row["eligible"] = row["loss_gap"] < g11.LOCK["gap_limit"] and row["dice_gap"] < g11.LOCK["gap_limit"]
        times = np.sum([caches[m]["latency_ms"] for m in members], axis=0, dtype=np.float64)
        overhead = cost["fusion_ms"].get(code)
        if overhead is not None:
            times += np.asarray(overhead)
        row.update(forward_passes=len(members), parameters=sum(caches[m]["parameters"] for m in members),
                   model_peak_allocated_mib=max(caches[m]["allocated_mib"] for m in members),
                   model_peak_reserved_mib=max(caches[m]["reserved_mib"] for m in members),
                   sequential_forward_median_ms=float(np.median(times[5:])),
                   fusion_cache_median_ms=float(np.median(overhead[5:])) if overhead is not None else 0.)
        comparisons.append(row)
    return comparisons, subgroups


def summarize_overlap(overlaps, changes, oracles):
    fields = ("pixels","both_correct","left_only_correct","right_only_correct","both_wrong","disagree","either_wrong")
    buckets = defaultdict(list)
    for row in overlaps:
        for group in g11.GROUPS:
            if in_group(row, group):
                buckets[row["split"], row["pair"], row["label"], group].append(row)
    stats = []
    for (split, pair, label, group), items in buckets.items():
        values = totals(items, fields)
        stats.append(dict(split=split, pair=pair, label=label, group=group, images=len(items), **values,
                          **{k+"_rate": rate(values[k], values["pixels"]) for k in fields[1:]},
                          error_jaccard=rate(values["both_wrong"], values["either_wrong"])))
    buckets.clear()
    for row in changes:
        for group in g11.GROUPS:
            if in_group(row, group):
                buckets[row["split"], row["model"], row["reference"], group].append(row)
    transitions = [dict(split=split, model=model, reference=reference, group=group, images=len(items),
                        **totals(items, TRANSITIONS)) for (split,model,reference,group), items in buckets.items()]
    buckets.clear()
    for row in oracles:
        for group in g11.GROUPS:
            if in_group(row, group):
                buckets[row["split"], row["pair"], group].append(row)
    oracle = [dict(split=split, pair=pair, group=group, images=len(items),
                   dice=mean(items, "dice"), iou=mean(items, "iou"))
              for (split,pair,group), items in buckets.items()]
    return stats, transitions, oracle


def paired_statistics(images):
    index = defaultdict(dict)
    for r in images:
        index[r["split"], r["model"]][r["key"]] = r
    comparisons = [(left, m) for left, members in g11.ENSEMBLES.items()
                   for m in dict.fromkeys((*members, "E0-B", "E0-W"))]
    report = []
    for split in ("monitor","val"):
        for left, right in comparisons:
            a, b = index[split,left], index[split,right]
            g11.require(a.keys() == b.keys(), "Bootstrap IDs differ")
            for group in g11.GROUPS:
                keys = [k for k in sorted(a) if in_group(a[k], group)]
                for measure in ("dice","iou","bf1_2px"):
                    if keys:
                        delta = np.array([a[k][measure]-b[k][measure] for k in keys])
                        low, high = paired_ci(delta, seed=g11.LOCK["bootstrap_seed"])
                        report.append(dict(split=split, model=left, reference=right, group=group, metric=measure,
                                           n=len(keys), effect=float(delta.mean()), ci_low=low, ci_high=high))
    return report


def decisions(comparison, subgroup):
    by_code = {r["model"]: r for r in comparison}
    sizes = {(r["model"], r["group"]): r for r in subgroup if r["split"] == "val"}
    lock = g11.LOCK
    for code, row in by_code.items():
        row.update(small_guard=None, promising=None, target_met=None, delta_dice_vs_B=None,
                   delta_monitor_dice_vs_B=None, delta_monitor_loss_vs_B=None)
        if code in g11.ENSEMBLES:
            base = by_code["E0-B"]
            guard = all(sizes[code,g]["dice"] >= sizes["E0-W",g]["dice"]-lock["small_dice_drop_limit"]
                        for g in ("under1","under5"))
            guard = guard and sizes[code,"under5"]["fpr"] <= sizes["E0-W","under5"]["fpr"]+lock["under5_fpr_increase_limit"]
            gain = row["val_dice"] - base["val_dice"]
            row.update(small_guard=guard, delta_dice_vs_B=gain,
                       delta_monitor_dice_vs_B=row["monitor_dice"]-base["monitor_dice"],
                       delta_monitor_loss_vs_B=row["monitor_loss"]-base["monitor_loss"],
                       promising=row["eligible"] and gain >= lock["gain_dice_B"]
                       and row["val_iou"] > base["val_iou"] and row["val_bf1_2px"] >= lock["bf1_min"] and guard)
        row["target_met"] = (row["eligible"] and row["val_dice"] >= lock["target_dice"]
                             and row["val_iou"] >= lock["target_iou"] and row["val_bf1_2px"] >= lock["bf1_min"])


def figures(comparison, subgroups, overlap):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    out = g11.OUT / "figures"
    out.mkdir(exist_ok=True)
    sizes = {(r["model"],r["group"]): r["dice"]*100 for r in subgroups if r["split"]=="val"}
    codes = [r["model"] for r in comparison]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    x = np.arange(len(codes))
    for i,(field,label) in enumerate((("val_dice","Dice"),("val_iou","IoU"),("val_bf1_2px","F1 biên"))):
        axes[0].bar(x+(i-1)*.22, [100*r[field] for r in comparison], .21, label=label)
    for i,(group,label) in enumerate((("under1","Dưới 1%"),("under5","Dưới 5%"))):
        axes[1].bar(x+(i-.5)*.27, [sizes[code,group] for code in codes], .26, label=label)
    for ax in axes:
        ax.set(xticks=x,xticklabels=codes,ylabel="%")
        ax.legend()
    axes[0].set_title("Kết quả trên tập xác thực")
    axes[1].set_title("Dice tổn thương nhỏ")
    fig.savefig(out/"validation_comparison.png", dpi=150)
    plt.close(fig)
    selected = [r for r in overlap if r["split"]=="val" and r["group"]=="all"]
    fig, ax = plt.subplots(figsize=(9,4.8),layout="constrained")
    bottom = np.zeros(len(selected))
    for field, label in (("both_correct_rate","Cả hai đúng"),("left_only_correct_rate","Chỉ bên trái đúng"),
                         ("right_only_correct_rate","Chỉ bên phải đúng"),("both_wrong_rate","Cả hai sai")):
        values = np.array([r[field]*100 for r in selected])
        ax.barh(range(len(values)), values, left=bottom, label=label)
        bottom += values
    ax.set(yticks=range(len(selected)), yticklabels=[f"{r['pair']} · {r['label']}" for r in selected],
           xlabel="% điểm ảnh", title="Mức độ bổ trợ theo lớp trên tập xác thực")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.12), ncol=2)
    fig.savefig(out/"pixel_complementarity.png", dpi=150)
    plt.close(fig)


def export(comparison, subgroup, images, overlaps, changes, oracles, replay, cost):
    g11.require([r["model"] for r in comparison] == [*g11.MODELS, *g11.ENSEMBLES], "Unexpected outcome matrix")
    decisions(comparison, subgroup)
    overview, transitions, oracle = summarize_overlap(overlaps, changes, oracles)
    paired = paired_statistics(images)
    for stem, values in (("comparison",comparison), ("subgroup_comparison",subgroup),
                         ("paired_statistics",paired), ("complementarity_analysis",overview),
                         ("replay_per_image",images), ("complementarity_per_image",overlaps),
                         ("ensemble_error_transitions",transitions), ("ensemble_error_transitions_per_image",changes),
                         ("oracle_upper_bound",oracle)):
        csv_out(g11.OUT/f"{stem}.csv", values)
    figures(comparison, subgroup, overview)

    def render(rows, fields):
        return table(fields, [[r[k] for k in fields] for r in rows])

    promising = [r["model"] for r in comparison if r["promising"]]
    targets = [r["model"] for r in comparison if r["target_met"]]
    signals = [r for r in overview if r["split"]=="val" and r["group"]=="all"]
    if promising:
        conclusion = ("Có tín hiệu để cân nhắc hợp nhất theo vùng hoặc chưng cất sang một mô hình. "
                      "Xác nhận bằng đối chứng đơn cùng ngân sách và lặp độc lập trước khi khóa phương pháp.")
    else:
        conclusion = ("NO-GO để chọn Soft Voting đồng trọng số làm phương pháp theo tiêu chí G11. "
                      "Các tỷ lệ đúng riêng và oracle giúp phân biệt thiếu thông tin bổ trợ với việc phép trung bình "
                      "chưa khai thác được thông tin. Nếu hai phía có lỗi được phía còn lại sửa, hướng tiếp theo "
                      "có thể kiểm tra là bộ chọn theo vùng hoặc chưng cất có kiểm soát dương tính giả.")
    lines = ["# G11 — Kiểm chứng tính bổ trợ giữa Mask2Former và SAM2-UNet",
             "Tập theo dõi 512 ảnh và tập xác thực 749 ảnh. Test khóa trong G11. "
             "Chỉ nạp các trạng thái EMA đã khóa. Không cập nhật tham số.",
             "## Xác minh suy luận lại",
             table(["Cấu hình","Nguồn","Ảnh xác thực khớp TP/FP/FN/TN","Sai lệch tuyệt đối tối đa"],
                   [(key, v["run"], v["native_confusion_rows_exact"], max(v["absolute_delta"].values()))
                    for key,v in replay.items()]),
             "## Kết quả và chênh lệch giữa tập theo dõi và tập xác thực",
             render(comparison, ("model","members","monitor_loss","val_loss","monitor_dice","val_dice","monitor_iou",
                                 "val_iou","val_miou","val_bf1_2px","val_precision","val_recall","val_fpr","val_fnr",
                                 "loss_gap","dice_gap","iou_gap","eligible","promising","target_met")),
             "Đơn vị các chỉ số trong bảng là tỷ lệ trên thang [0, 1]. "
             "Mô hình đơn nội suy logit trực tiếp về kích thước gốc như G4. Ensemble tính trung bình xác suất "
             "trên lưới 512 × 512, đổi sang logit FP32 rồi nội suy về ảnh gốc trước khi ngưỡng hóa tại 0,5.",
             "## Tổn thương nhỏ và thành phần bỏ sót",
             render([r for r in subgroup if r["split"]=="val" and r["group"] in ("under1","under5")],
                    ("model","group","n","dice","iou","bf1_2px","fpr","fnr","missed")),
             "Bảng CSV có cả bốn tầng diện tích không chồng lấn và nhóm dưới 5% gộp.",
             "## Bổ trợ ở cấp điểm ảnh",
             render(signals, ("pair","label","both_correct_rate","left_only_correct_rate","right_only_correct_rate",
                              "both_wrong_rate","disagree_rate","error_jaccard")),
             "Các tỷ lệ gộp điểm ảnh trong từng lớp nhãn gốc. Jaccard lỗi = số điểm cả hai sai chia cho số điểm ít nhất một mô hình sai.",
             render([r for r in oracle if r["split"]=="val" and r["group"]=="all"], ("pair","images","dice","iou")),
             "Oracle dùng nhãn gốc để chọn dự đoán đúng khi có. Kết quả này chỉ đo tiềm năng lý thuyết.",
             render([r for r in transitions if r["split"]=="val" and r["group"]=="all"],
                    ("model","reference","fixed_fn","fixed_fp","new_fn","new_fp")),
             "## Lỗi xa biên và đóng góp BCE",
             render(comparison, ("model","val_fp_bce","val_fn_bce","val_fp_far_bce","val_fn_far_bce",
                                 "val_fp_high_far","val_fn_high_far","val_missed")),
             "Các đại lượng BCE và lỗi độ tin cậy ≥0,9 dùng lưới 512 và khoảng cách đến biên nhãn gốc >2 px. "
             "Số thành phần bỏ sót tính ở kích thước gốc với liên thông 8.",
             "## Độ bất định ghép cặp theo ảnh",
             render([r for r in paired if r["split"]=="val" and r["group"]=="all"],
                    ("model","reference","metric","effect","ci_low","ci_high")),
             "Bootstrap lấy mẫu lại 2.000 lần theo ID ảnh. Mốc trọng số đã chọn trên Validation "
             "nên kết quả là thăm dò và chưa xác nhận độc lập.",
             "## Chi phí suy luận",
             render(comparison, ("model","forward_passes","parameters","model_peak_allocated_mib",
                                 "model_peak_reserved_mib","sequential_forward_median_ms","fusion_cache_median_ms")),
             f"Độ trễ tổ hợp là ước lượng từ tổng thời gian CUDA của các lượt forward ghép theo ảnh, "
             f"cộng thời gian chuẩn hóa lưới và hợp nhất. Peak VRAM là mức cao nhất khi nạp tuần tự từng mô hình; "
             f"bước phân tích cache riêng đạt {cost['replay_peak_allocated_mib']:.0f} MiB cấp phát.",
             "## Kết luận theo tiêu chí đã khóa",
             f"Đạt PROMISING: {', '.join(promising) if promising else 'không có'}. "
             f"Đạt TARGET MET: {', '.join(targets) if targets else 'không có'}.",
             render([r for r in comparison if r["model"] in g11.ENSEMBLES],
                    ("model","delta_dice_vs_B","delta_monitor_dice_vs_B","delta_monitor_loss_vs_B","small_guard")),
             "Kết quả tốt trên Validation và việc giảm gap cần được xét đồng thời với biến động thực tế ở Monitor.",
             conclusion]
    (g11.OUT/"G11_COMPLEMENTARITY_REPORT.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
