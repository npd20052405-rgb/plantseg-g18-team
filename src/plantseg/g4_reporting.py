"""Render convergence and summarize the single G4 run after final evaluation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def streak(history):
    longest = run = 0
    for row in history:
        run = run+1 if row["both_gap_pass"] else 0
        longest = max(longest,run)
    return longest


def report(out, history, best_epoch, config, environment, test, reason, peaks):
    best = history[best_epoch-1]
    figures = (
        ("01_loss", "Loss", ("train_monitor_loss","validation_loss"), None),
        ("02_f1", "Foreground Dice/F1 macro", ("train_monitor_f1","validation_f1"), None),
        ("03_loss_gap", "Loss gap", ("loss_gap",), .1),
        ("04_f1_gap", "F1 gap", ("f1_gap",), .1),
        ("05_optimization", "Loss", ("optimization_loss","optimization_bce","optimization_dice",
                                      "validation_bce","validation_dice"),None),
        ("06_lr", "Learning rate", ("lr",),None),
    )
    labels = {"train_monitor_loss":"Train-Monitor","validation_loss":"Validation",
              "train_monitor_f1":"Train-Monitor","validation_f1":"Validation",
              "optimization_loss":"Train BCE + Dice (augmentation)","optimization_bce":"Train BCE",
              "optimization_dice":"Train Dice loss","validation_bce":"Validation BCE",
              "validation_dice":"Validation Dice loss","loss_gap":"Loss gap","f1_gap":"F1 gap","lr":"Learning rate"}
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    for name, ylabel, keys, target in figures:
        fig,ax = plt.subplots(figsize=(8,4.2),layout="constrained")
        for key in keys:
            ax.plot([r["epoch"] for r in history],[r[key] for r in history],label=labels[key])
        ax.axvline(best_epoch, color="gray",linestyle=":",label=f"Best epoch {best_epoch}")
        if target is not None:
            ax.axhline(target,color="firebrick",linestyle="--",label="Ngưỡng 0,1")
        ax.set(xlabel="Epoch",ylabel=ylabel)
        ax.legend()
        fig.savefig(folder/f"{name}.png",dpi=220)
        fig.savefig(folder/f"{name}.svg")
        plt.close(fig)
    warnings = sum(bool(r["overfit_warning"]) for r in history)
    fit = "GAP_TARGET_MET" if best["both_gap_pass"] else "GAP_TARGET_NOT_MET"
    lead = f"# G4 — SegFormer-B0\n\nSeed {config['seed']}. Benchmark PlantSeg Leakage-Safe Extended. "
    detail = f"""
Manifest SHA-256 `{environment['benchmark_sha256']}`. GPU {environment['gpu']}, PyTorch
{environment['torch']}, CUDA {environment['cuda']}. Số tham số {environment['parameters']:,}.
Đầu vào {config['size']} × {config['size']}. AdamW, LR ban đầu danh định {config['learning_rate']},
weight decay {config['weight_decay']}, warmup {config['warmup_epochs']} epoch rồi cosine decay.
BCEWithLogits + Soft Dice (1:1). Flip ngang 50%, dọc 15%, xoay ±8° với xác suất 35%,
brightness/contrast 0,9–1,1. Batch {config['batch']}, tích lũy {config['accumulation']}
(batch hiệu dụng tối đa {config['batch']*config['accumulation']}). AMP FP16.
MiT-B0 và decoder từ NVIDIA ADE20K checkpoint, đầu phân loại 1 kênh khởi tạo lại.

## Validation và độ tổng quát hóa

Số epoch {len(history)}. Best epoch {best_epoch}. Lý do dừng `{reason}`.
Train-Monitor dùng {config['monitor_size']} ảnh Train cố định, chọn ngẫu nhiên với seed 42.
Gap được ước lượng trên tập con này. Chọn best theo macro Dice lớp tổn thương trên toàn Validation.

| Chỉ số tại best checkpoint | Giá trị |
|---|---:|
| Validation Dice/F1 | {best['validation_f1']:.6f} |
| Validation IoU | {best['validation_iou']:.6f} |
| Validation Loss | {best['validation_loss']:.6f} |
| Train-Monitor Loss | {best['train_monitor_loss']:.6f} |
| Train-Monitor F1 | {best['train_monitor_f1']:.6f} |
| Loss Gap | {best['loss_gap']:.6f} |
| F1 Gap | {best['f1_gap']:.6f} |
| Loss Gap < 0,1 | {best['loss_gap_pass']} |
| F1 Gap < 0,1 | {best['f1_gap_pass']} |
| Cả hai ngưỡng | {best['both_gap_pass']} |

Trạng thái `{fit}`. Chuỗi dài nhất đạt cả hai ngưỡng là {streak(history)} epoch,
{sum(r['both_gap_pass'] for r in history)} epoch đạt đồng thời. Số epoch duy trì ít nhất ba liên tiếp
được xác định bởi chuỗi dài nhất ≥ 3. Có {warnings} epoch được gắn cảnh báo theo xu hướng trượt;
xem `metrics.csv` và đường Train-Monitor/Validation để đối chiếu. Gap nhỏ cần được đọc cùng
Validation F1 và mức loss.

## Test cuối cùng

Sigmoid sau nội suy bilinear logits về kích thước PNG gốc, threshold 0,5.
Dice/IoU foreground tính riêng macro theo ảnh và micro từ tổng TP/FP/FN.
Boundary-F1 dùng khoảng cách Euclid với tolerance 1/2/3/5 px và 0,25/0,5/0,75/1% đường chéo.
Boundary IoU dùng độ rộng 2% đường chéo. Bảng dưới là macro. JSON có cả macro/micro.
Nhóm 1.509 ảnh được xác định qua cờ QC nguồn. Vẫn có thể tồn tại sai sót annotation.

| Phạm vi | Ảnh | Dice | IoU | Precision | Recall | Boundary-F1 2px | Boundary IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for key,label in (("all","Test chính"),("unflagged","Độ nhạy"),("flagged","Cờ QC nghiêm trọng")):
        row = test[key]
        values = " | ".join(f"{row['macro'][k]:.6f}" for k in
                            ("dice","iou","precision","recall","bf1_2px","boundary_iou_2pct"))
        detail += f"| {label} | {row['images']} | {values} |\n"
    detail += f"""
## Thực thi

Thời gian epoch cộng dồn {sum(r['duration_s'] for r in history)/3600:.2f} giờ.
Peak CUDA allocated qua các phiên {peaks:.1f} MiB.
Checkpoint `best.pt` và `last.pt`. Biểu đồ tại `figures/`. Bản ghi metrics Test tại
`test_metrics.json`, đồ thị không làm mượt. Khởi tạo và lỗi thực thi được ghi ở
`training.log` và `error.log`.
"""
    (out/"REPORT.md").write_text(lead+detail,encoding="utf8")
