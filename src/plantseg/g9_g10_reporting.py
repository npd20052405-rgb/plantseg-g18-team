"""Export completed G9/G10 Validation artifacts and paired contrasts."""
import numpy as np

from . import g9_g10_pilot as pilot
from .g7_boundary_report import csv_out, paired_ci, table
from .g8_reporting import area_metrics, plots, read, rows, summary_row

CONTRASTS = (("G9-A", "B07"), ("G9-B", "B06"), ("G9-C", "G9-A"),
             ("G10-M", "G9-A"), ("G10-W", "G10-M"), ("G10-T", "G10-M"),
             ("G10-F", "G10-W"), ("G10-F", "G10-T"))
DIRECT = {"G9-A": "B07", "G9-B": "B06", "G9-C": "G9-A", **dict.fromkeys(pilot.MODES, "G9-A")}
GROUPS = {"under1": (0, .01), "under5": (0, .05), "s2": (.01, .05), "s3": (.05, .1),
          "s4": (.1, 1.01), "all": (0, 1.01)}


def report_smoke(proof):
    fields = ("state", "parameters", "trainable", "peak_allocated_mib", "peak_reserved_mib",
              "gpu_total_mib", "seconds_per_step", "updates", "reason")
    lines = ["# Kiểm thử CUDA G9–G10",
             "Ảnh Train 512 × 512, AMP FP16, lô vật lý 1, tích lũy 8. Trọng số smoke không dùng để huấn luyện.",
             table(["Lượt", *fields], [(n, *(r.get(k) for k in fields)) for n, r in proof["runs"].items()]),
             "Dữ liệu Test khóa. smoke.json lưu dấu vân tay nguồn và số đo gradient."]
    (pilot.REPORT / "cuda_smoke.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def guarded(left, right, settings):
    limits = settings["guardrails"]
    values = [(left.get(f"{g}_{m}"), right.get(f"{g}_{m}"))
              for g in ("under1", "under5") for m in ("dice", "fpr")]
    if any(a is None or b is None for a, b in values):
        return None
    return all(a-b >= -limits["max_small_dice_drop"] if i % 2 == 0
               else a-b <= limits["max_small_fpr_increase"] for i, (a, b) in enumerate(values))


def report_results(settings, proof, report=None):
    report = report or pilot.REPORT
    folders = {"B06": pilot.B06, "B07": pilot.B07,
               **{name: pilot.folder(name) for name in settings["order"]}}
    comparison = {"constrained": [], "unconstrained": []}
    image_scores = {}
    sizes, mechanisms, mechanism_images = [], [], {}
    for name, path in folders.items():
        status = read(path / "status.json")
        history_path = next((path / f for f in ("history.csv", "training.csv") if (path/f).is_file()), None)
        history = rows(history_path) if history_path else []
        eligible = [int(r["epoch"]) for r in history if float(r["loss_gap"]) < .1 and float(r["f1_gap"]) < .1]
        for policy in comparison:
            source = path / f"{policy}_validation_summary.json"
            result = read(source) if source.is_file() and status["state"] == "COMPLETED" else None
            state = status["state"]
            if state == "COMPLETED" and policy == "constrained" and not result:
                state = "NO_ELIGIBLE_CHECKPOINT"
            row, records = summary_row(name, state, result, path, policy, len(eligible))
            if records:
                pilot.require(len(records) == len({r["key"] for r in records}) == 749
                              and all(r["key"].startswith("val/") for r in records), "Invalid Validation CSV")
                if name in {"B06", "B07"}:
                    g5 = pilot.ROOT / f"reports/g5_validation/spatial_{'B' if policy=='constrained' else 'A'}_{name}.csv"
                    if g5.is_file():
                        spatial = {r["key"]: r for r in rows(g5)}
                        pilot.require(set(spatial) == {r["key"] for r in records}, "Historical spatial IDs differ")
                        if all("missed" in spatial[r["key"]] and
                               abs(float(spatial[r["key"]]["dice"]) - float(r["dice"])) < 1e-5 for r in records):
                            records = [{**r, "missed": spatial[r["key"]]["missed"]} for r in records]
            smoke = proof["runs"].get(name, {})
            row.update(reason=status.get("reason"), last_eligible_epoch=eligible[-1] if eligible else None,
                       trainable=result.get("trainable") if result else smoke.get("trainable"),
                       counted_macs=smoke.get("estimate", {}).get("counted_macs"),
                       ELIGIBLE=None, PROMISING=None, FUZZY_SIGNAL=None, TARGET_MET=None,
                       small_guard_direct=None, small_guard_B07=None)
            row["counted_flops"] = None if row["counted_macs"] is None else 2 * row["counted_macs"]
            image_scores[name, policy] = {r["key"]: r for r in records}
            for group, (lo, hi) in GROUPS.items():
                area = area_metrics(records, lo, hi)
                row[f"{group}_missed"] = area.get("missed")
                sizes.append({"model": name, "policy": policy, "group": group, "state": state,
                              **{k: area.get(k) for k in ("n", "dice", "iou", "fpr", "fnr", "missed")}})
            fusion_path = path / f"{policy}_fusion.csv"
            if result and fusion_path.is_file():
                diagnostics = rows(fusion_path)
                mechanism_images[name, policy] = diagnostics
                for key in diagnostics[0]:
                    if key == "key":
                        continue
                    v = np.array([float(r[key]) for r in diagnostics])
                    mechanisms.append(dict(model=name, policy=policy, measure=key, mean=v.mean(),
                                           across_image_std=v.std(), q10=np.quantile(v, .1),
                                           median=np.median(v), q90=np.quantile(v, .9)))
            comparison[policy].append(row)
    primary = {r["model"]: r for r in comparison["constrained"]}
    main = list(primary.values())
    for name in settings["order"]:
        a, b = primary[name], primary[DIRECT[name]]
        eligible = a["dice"] is not None
        a["ELIGIBLE"] = eligible
        a["small_guard_direct"] = guarded(a, b, settings)
        a["small_guard_B07"] = guarded(a, primary["B07"], settings) if name in pilot.MODES else None
        both = eligible and b["dice"] is not None
        screen = bool(both and a["dice"] - b["dice"] >= .01 and a["small_guard_direct"]
                      and all(a[k] > b[k] for k in ("iou", "bf1_2px")))
        a["PROMISING"] = "PENDING_MECHANISM_REVIEW" if screen else "NOT_MET"
        a["TARGET_MET"] = bool(eligible and a["dice"] >= .76 and a["iou"] >= .65
                               and a["bf1_2px"] >= .35 and a["loss_gap"] < .1 and a["dice_gap"] < .1)
        a["FUZZY_SIGNAL"] = None
    a, b = primary["G10-F"], primary["G10-W"]
    fuzzy_screen = (a["dice"] is not None and b["dice"] is not None and a["dice"] - b["dice"] >= .005
                    and a["iou"] > b["iou"] and a["bf1_2px"] > b["bf1_2px"] and guarded(a, b, settings)
                    and all(a[f"{g}_fnr"] <= b[f"{g}_fnr"] + .005 for g in ("under1", "under5")))
    a["FUZZY_SIGNAL"] = "PENDING_CAPACITY_REVIEW" if fuzzy_screen else "NOT_MET"
    for policy, records in comparison.items():
        label = "gap_constrained" if policy == "constrained" else policy
        csv_out(report / f"comparison_{label}.csv", records)
    csv_out(report / "comparison_small_lesions.csv", sizes)
    if mechanisms:
        csv_out(report / "fusion_diagnostics.csv", mechanisms)
    intervals = []
    for left, right in CONTRASTS:
        for policy in comparison:
            a, b = image_scores[left, policy], image_scores[right, policy]
            if not a or not b:
                continue
            pilot.require(set(a) == set(b) and len(a) == 749, "Invalid paired Validation comparison")
            for group in ("all", "under1", "under5"):
                lo, hi = GROUPS[group]
                keys = [key for key in sorted(a) if lo <= float(a[key]["lesion_fraction"]) < hi]
                for metric in ("dice", "iou", "bf1_2px"):
                    delta = np.array([float(a[key][metric]) - float(b[key][metric]) for key in keys])
                    low, high = paired_ci(delta)
                    intervals.append(dict(contrast=f"{left} − {right}", policy=policy,
                                          group=group, metric=metric, n=len(keys),
                                          effect=delta.mean(), low=low, high=high))
    if intervals:
        csv_out(report / "paired_bootstrap.csv", intervals)
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    plots(figures, pilot.G9, tuple(n for n in settings["order"] if n.startswith("G9-")), main, {})
    plots(figures, pilot.G10, tuple(pilot.MODES), main, {})
    if mechanism_images:
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for name in pilot.MODES:
            data = mechanism_images.get((name, "constrained"))
            if data:
                for ax, metric in zip(axes, ("residual_over_decoder", "gate_entropy", "pair_RG_abs_mean"), strict=True):
                    if metric in data[0]:
                        ax.hist([float(r[metric]) for r in data], bins=20, histtype="step", label=name)
                    ax.set(xlabel=metric, ylabel="Số ảnh")
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        fig.savefig(figures / "residual_capacity.png", dpi=150)
        plt.close(fig)
    qualified = [r for r in main if r["dice"] is not None]
    best = max(qualified, key=lambda r: r["dice"]) if qualified else None
    fields = ("state", "epoch", "epochs", "eligible_epochs", "last_eligible_epoch", "dice", "iou", "miou",
              "bf1_2px", "bf1_0.75pct", "boundary_iou_2pct", "precision", "recall", "loss_gap", "dice_gap", "iou_gap")
    resources = ("parameters", "trainable", "counted_macs", "counted_flops", "latency_ms", "allocated_mib",
                 "reserved_mib", "seconds")
    def display(keys, records):
        return table(["Mô hình", *keys], [(r["model"], *(r.get(k) for k in keys)) for r in records])

    lines = ["# G9–G10 — Báo cáo Validation",
             "Test khóa. Chỉ số và gap trong các bảng là tỷ lệ [0, 1]. Seed 42.",
             "## Mốc chính có ràng buộc", display(fields, main),
             "## Mốc Dice xác thực cao nhất", display(fields, comparison["unconstrained"]),
             "## Tổn thương nhỏ và thành phần bỏ sót",
             display(("under1_n", "under1_dice", "under1_fpr", "under1_fnr", "under1_missed",
                      "under5_n", "under5_dice", "under5_fpr", "under5_fnr", "under5_missed"), main),
             "## Chi phí", display(resources, main),
             "MAC/FLOP chỉ gồm toán tử được PyTorch profiler hỗ trợ. Độ trễ truyền xuôi CUDA FP16, batch 1.",
             "## Chẩn đoán lỗi và đặc trưng",
             display(("fp_high", "fn_high", "fp_far_bce", "fn_far_bce"), main),
             "FP/FN và BCE ở lưới 512. Vùng xa nằm ngoài vùng cách biên nhãn gốc tối đa hai pixel. "
             "CSV fusion lưu chuẩn đặc trưng, tỷ lệ residual, entropy và hệ số Möbius hiệu dụng.",
             "## Hiệu ứng ghép cặp theo ảnh",
             table(["So sánh", "Chỉ số", "Hiệu ứng", "Cận dưới", "Cận trên"],
                   [(r["contrast"], r["metric"], r["effect"], r["low"], r["high"])
                    for r in intervals if r["policy"] == "constrained" and r["group"] == "all"]),
             "CI đo biến động giữa ảnh Validation đã chọn mốc. Độ lặp giữa seed chưa được đo.",
             "## Tiêu chí nghiên cứu", display(("ELIGIBLE", "PROMISING", "FUZZY_SIGNAL", "TARGET_MET",
                                               "small_guard_direct", "small_guard_B07"), main),
             f"Mốc hợp lệ có Dice cao nhất là {best['model']} ({best['dice']:.4f})." if best
             else "Không có mốc đủ điều kiện.",
             "G9-C bị chặn vì objective SAM2-UNet không có Soft Dice. "
             "So sánh G9-A/B với B07/B06 đo hiệu ứng gộp tăng cường quang học và EMA. "
             "So sánh F với T đồng thời thay đổi năng lực cổng.",
             "Kết quả một seed và Validation đã dùng nhiều vòng phát triển. "
             "Nhận định về cơ chế cần đối chiếu chẩn đoán theo ảnh và lặp nhiều seed ghép cặp "
             "sau khi khóa phương pháp. Choquet, residual và SAM2 đều có tiền lệ."]
    (report / "G9_G10_FINAL_REPORT.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
