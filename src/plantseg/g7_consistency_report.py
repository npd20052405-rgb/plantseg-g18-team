"""Report G7.2-B from committed Validation artifacts."""
from . import g7_crps as k3
from .g7_ablation_report import STRATA, groups, md_table, num, pct


METRICS = ("dice", "iou", "miou", "precision", "recall", "bf1_2px", "bf1_0.75pct", "boundary_iou_2pct")
HEADINGS = ("Dice", "Lesion IoU", "mIoU", "Precision", "Recall", "BF1 2 px", "BF1 0,75%", "BIoU 2%")
PARTS = ("train_monitor_bce", "validation_bce", "train_monitor_soft_dice_loss", "validation_soft_dice_loss",
         "train_monitor_loss", "validation_loss", "train_monitor_f1", "validation_f1", "loss_gap", "f1_gap")


def eligible(row):
    return float(row["loss_gap"]) < .1 and float(row["f1_gap"]) < .1


def group_metrics(spatial_file, boundary_file, keys):
    summaries, per_image = groups(spatial_file, keys)
    boundaries = {r["key"]: r for r in k3.rows(boundary_file)}
    k3.require(set(boundaries) == keys, "Boundary records do not match Validation IDs")
    for key, row in per_image.items():
        k3.require(all(int(boundaries[key][name]) == row[name] for name in ("tp", "fp", "fn", "tn")),
                   "Spatial and boundary confusion counts differ")
    for name, lo, hi, count in STRATA:
        members = [key for key, row in per_image.items() if lo <= row["fraction"] < hi]
        for metric in ("bf1_2px", "bf1_0.75pct", "boundary_iou_2pct"):
            summaries[name][metric] = sum(float(boundaries[key][metric]) for key in members)/count
    return summaries


def semantic_result(model_main, hist, spatial):
    p0, p1 = model_main["P0"], model_main["P1"]
    base = model_main["K0"]
    small = spatial.get("P1", {}).get("under5pct")
    base_small = spatial["K0"]["under5pct"]
    delta = lambda left, right: left["validation"]["macro"]["dice"] - right["validation"]["macro"]["dice"]
    checks = {
        "P1 có checkpoint đạt cả hai gap": p1 is not None,
        "P1 − K0 ≥ 1,0 điểm Dice": delta(p1, base) >= .01 if p1 else None,
        "P1 − P0 ≥ 0,5 điểm Dice": delta(p1, p0) >= .005 if p1 and p0 else None,
        "Có epoch hợp lệ của P1 sau epoch 3": any(eligible(r) and int(r["epoch"]) > 3 for r in hist["P1"]),
        "Dice <5% giảm tối đa 0,5 điểm so với K0": small["dice"]-base_small["dice"] >= -.005 if small else None,
        "FPR <5% tăng tối đa 0,5 điểm so với K0": small["fpr"]-base_small["fpr"] <= .005 if small else None,
        "Bỏ sót thành phần <5% không tăng": small["missed"] <= base_small["missed"] if small else None,
    }
    if all(checks.values()):
        result = "GO"
    elif p1 and checks["P1 − K0 ≥ 1,0 điểm Dice"]:
        result = "PARTIAL-SIGNAL"
    else:
        result = "NO-GO"
    return result, checks


def write(run, report, keys, metadata):
    root = k3.ROOT
    folders = {"K0": k3.BASE_PATH,
               "B06": root/"runs/g4_baseline_v3_continuation/B06_recovery_amp256",
               "B07": root/"runs/g4_baseline_v3_continuation/B07",
               "P0": run/"P0", "P1": run/"P1"}
    summaries = {}
    for policy in ("constrained", "unconstrained"):
        summaries[policy] = {}
        for model, folder in folders.items():
            path = folder/f"{policy}_validation_summary.json"
            summaries[policy][model] = k3.read(path) if path.is_file() else None
    main, other = summaries["constrained"], summaries["unconstrained"]
    histories = {model: k3.rows(folder/("history.csv" if model in ("P0", "P1") else "training.csv"))
                 for model, folder in folders.items()}
    spatial = {}
    for model in ("K0", "P0", "P1"):
        if main[model]:
            metrics = folders[model]/"constrained_validation_metrics.csv"
            sources = k3.REPORT/"k0_spatial_per_image.csv" if model == "K0" else metrics
            spatial[model] = group_metrics(sources, metrics, keys)
            k3.require(abs(spatial[model]["all"]["dice"]-main[model]["validation"]["macro"]["dice"]) < 1e-10,
                       f"{model} area aggregation differs from checkpoint Macro Dice")
    decision, criteria = semantic_result(main, histories, spatial)
    k3.v3.save_json(run/"pilot_results.json", {"decision": decision, "criteria": criteria, "test_locked": True,
                                             "primary": main, "supplementary": other, "area_groups": spatial})

    def summary_row(model, summary):
        history = histories[model]
        epochs = [int(r["epoch"]) for r in history if eligible(r)]
        prefix = [model, len(history), len(epochs), epochs[-1] if epochs else "—"]
        if summary is None:
            return [*prefix, "NO_ELIGIBLE_CHECKPOINT", *(["—"]*11)]
        row = summary["best_monitor"]
        iou_gap = abs(float(row["train_monitor_iou"])-float(row["validation_iou"]))
        return [*prefix, summary["best_epoch"], *(pct(summary["validation"]["macro"][m]) for m in METRICS),
                num(row["loss_gap"]), num(row["f1_gap"]), num(iou_gap)]

    cfg = k3.read(run/"P0/config.json")
    weak, strong = [cfg["pilot"][f"{v}_brightness_contrast"] for v in ("weak", "strong")]
    lines = [
        "# G7.2-B — Pilot SegFormer-B2: P0 và P1",
        f"**Thực thi hoàn tất. Kết luận pilot: {decision}.**",
        "Bảng chính dùng EMA của P0/P1 và checkpoint gốc của K0/B06/B07. "
        "P1 − P0 đo tác động bổ sung của consistency. P0 − K0 đo gói augmentation và EMA.",
        "## Dữ liệu, provenance và cấu hình",
        f"Manifest `{k3.v3.EXPECTED_SHA}`, Train 4.442, Train-Monitor 512, Validation 749. Test khóa.",
        f"Pretrained `{cfg['source']}`, SHA-256 `{cfg['weights_sha256']}`. "
        f"Student ban đầu P0/P1 có cùng hash `{metadata['initial_student_sha256']}`. "
        f"Seed 42, ảnh 512, AMP FP16, batch {cfg['batch']} × accumulation {cfg['accumulation']} = 8. "
        f"AdamW, LR {cfg['lr']}, weight decay {cfg['weight_decay']}, warmup 3, cosine, tối đa 60 epoch, "
        "early stopping trên EMA Validation Dice, patience 10 và min delta 0,0001.",
        f"Brightness/contrast weak {weak} và strong {strong}. EMA decay {cfg['pilot']['ema_decay']}, "
        "chép buffers và cập nhật sau optimizer step thành công. "
        f"P1 thêm MSE xác suất cân bằng lớp GT Train với alpha đến {cfg['pilot']['alpha_max']} sau "
        f"{cfg['pilot']['alpha_ramp_epochs']} epoch. Evaluation Loss chung là BCE + Soft Dice.",
        "## Bảng chính — checkpoint đạt đồng thời hai gap < 0,1",
        md_table(["Model", "Tổng epoch", "Số hợp lệ", "Hợp lệ cuối", "Epoch", *HEADINGS,
                  "Loss Gap", "Dice Gap", "IoU Gap"],
                 [summary_row(model, main[model]) for model in folders]),
        "## Phân tích phụ — Dice cao nhất toàn lượt",
    ]
    secondary = []
    for model, result in other.items():
        row = summary_row(model, result)
        secondary.append([*row, "PASS" if eligible(result["best_monitor"]) else "FAIL"])
    lines.append(md_table(["Model", "Tổng epoch", "Số hợp lệ", "Hợp lệ cuối", "Epoch", *HEADINGS,
                           "Loss Gap", "Dice Gap", "IoU Gap", "Đủ điều kiện"], secondary))
    lines.extend([
        "## Phân rã loss tại các checkpoint",
        "Train-Monitor BCE và Soft Dice của các baseline lịch sử chỉ ghi khi artifact có số liệu. "
        "Mỗi epoch của P0/P1 có đầy đủ hai thành phần cho cả Monitor và Validation trong history.csv.",
    ])
    losses = []
    for policy, results in summaries.items():
        for model, result in results.items():
            if result is None:
                continue
            row = dict(result["best_monitor"])
            row.setdefault("validation_bce", result["validation"].get("bce"))
            row.setdefault("validation_soft_dice_loss", result["validation"].get("dice_loss"))
            values = [pct(row.get(key)) if key.endswith("_f1") else num(row.get(key)) for key in PARTS]
            losses.append([model, policy, result["best_epoch"], *values])
    lines.append(md_table(["Model", "Checkpoint", "Epoch", "TM BCE", "Val BCE", "TM Soft Dice Loss",
                           "Val Soft Dice Loss", "TM Loss", "Val Loss", "TM Dice", "Val Dice",
                           "Loss Gap", "Dice Gap"], losses))
    lines.extend(["## Diễn biến huấn luyện và tài nguyên"])
    dynamics, resources = [], []
    for model, history in histories.items():
        final = history[-1]
        lowest = min(history, key=lambda r: float(r["validation_loss"]))
        first_bad = next((r["epoch"] for r in history if not eligible(r)), "—")
        dynamics.append([model, first_bad, lowest["epoch"], num(lowest["validation_loss"]),
                         pct(final["validation_f1"]), num(final["loss_gap"]), num(final["f1_gap"])])
        result = other[model]
        resources.append([model, result["parameters"], num(result["training_seconds"]/60, 2),
                          num(result["peak_cuda_mib"], 1), num(result.get("peak_cuda_reserved_mib"), 1),
                          result["stop_reason"] or "—",
                          sum(int(r["optimizer_updates"]) for r in history) if model in ("P0", "P1") else "—"])
    lines.extend([md_table(["Model", "Mất điều kiện lần đầu", "Epoch Val Loss thấp nhất", "Val Loss thấp nhất",
                            "Val Dice cuối", "Loss Gap cuối", "Dice Gap cuối"], dynamics),
                  md_table(["Model", "Tham số suy luận", "Phút qua epoch", "Peak allocated MiB",
                            "Peak reserved MiB", "Lý do dừng", "Optimizer steps thành công"], resources),
                  "P0/P1 có cùng lịch, giới hạn epoch và số step dự kiến mỗi epoch. "
                  "Số step thực tế có thể khác do early stopping hoặc AMP skip. "
                  "Thời gian lịch sử dùng phép đo đã lưu ở các lượt; chỉ so sánh có điều kiện.",
                  "## Tổn thương nhỏ, đường biên và thành phần liên thông",
                  "Dice/IoU/Precision/Recall/BF1 là macro theo ảnh. FPR/FNR gộp theo pixel. "
                  "Bỏ sót nghĩa là thành phần GT không giao với dự đoán. Vành dùng định nghĩa G7.1."])
    fields = ("dice", "iou", "precision", "recall", "bf1_2px", "bf1_0.75pct", "boundary_iou_2pct",
              "fpr", "fnr", "ring_fpr", "outside_fpr", "coverage")
    lines.append(md_table(["Model", "Nhóm", "n", "Dice", "IoU", "Precision", "Recall", "BF1 2px",
                           "BF1 0,75%", "BIoU 2%", "FPR", "FNR", "FPR trong vành", "FPR ngoài vành",
                           "Độ phủ", "Bỏ sót / tổng"],
                          [[m, group, vals["n"], *(pct(vals[field]) for field in fields),
                            f"{int(vals['missed'])}/{int(vals['components'])}"]
                           for m, all_groups in spatial.items() for group, vals in all_groups.items()]))
    base_loss = main["K0"]["best_monitor"]
    base_small = spatial["K0"]["under5pct"]
    for left, right in (("P1", "P0"), ("P0", "K0")):
        if main[left] and main[right]:
            delta = main[left]["validation"]["macro"]["dice"]-main[right]["validation"]["macro"]["dice"]
            lines.append(f"- **{left} − {right}, toàn Validation:** Macro Dice {100*delta:+.2f} điểm %.")
    p1 = main["P1"]
    if p1:
        dice = p1["validation"]["macro"]["dice"]
        lines.append(f"- **Mốc 75% trên checkpoint hợp lệ của P1:** {'đạt' if dice >= .75 else 'chưa đạt'} ({pct(dice)}).")
    for model in ("P0", "P1"):
        if model not in spatial:
            lines.append(f"- **{model}:** thiếu checkpoint hợp lệ cho so sánh chính.")
            continue
        s = spatial[model]["under5pct"]
        lines.append(f"- **{model} − K0, nhóm <5%:** Dice {100*(s['dice']-base_small['dice']):+.2f} điểm %, "
                     f"FPR {100*(s['fpr']-base_small['fpr']):+.2f} điểm %, "
                     f"bỏ sót {int(s['missed']-base_small['missed']):+d} thành phần.")
        m = main[model]["best_monitor"]
        if m["f1_gap"] < base_loss["f1_gap"] and m["train_monitor_f1"] < base_loss["train_monitor_f1"] and m["validation_f1"] <= base_loss["validation_f1"]:
            lines.append(f"- **{model}:** Dice Gap giảm cùng Train-Monitor Dice, còn Val Dice không tăng. "
                         "Chưa có bằng chứng cải thiện tổng quát hóa.")
        if m["loss_gap"] < base_loss["loss_gap"] and (m["validation_loss"] > base_loss["validation_loss"] or m["validation_f1"] < base_loss["validation_f1"]):
            lines.append(f"- **{model}:** Loss Gap thấp hơn K0 đi kèm Validation Loss cao hơn hoặc Dice thấp hơn. "
                         "Xem các số đo trong bảng phân rã loss.")
    lines.extend(["## Tiêu chí đi tiếp và giới hạn",
                  md_table(["Điều kiện", "Kết quả"], [[key, "PASS" if ok else "FAIL" if ok is False else "Thiếu checkpoint"]
                                                      for key, ok in criteria.items()]),
                  "Đây là pilot một seed trên Validation đã dùng để lựa chọn. "
                  "B06/B07 có pretrained, mô hình và objective khác, dùng làm mốc mô tả.",
                  "Nếu có tín hiệu, đề xuất đối chứng EMA-only với augmentation G4, consistency trung bình đều, "
                  "đối chứng công bố phù hợp và xác nhận multi-seed sau phê duyệt. Test tiếp tục khóa."])
    path = report/"G7_2B_P0_P1_REPORT.md"
    k3.v3.atomic(path, lambda p: p.write_text("\n\n".join(lines)+"\n", encoding="utf-8"))
    return path, decision
