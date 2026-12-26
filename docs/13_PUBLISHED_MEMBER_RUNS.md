# Phân công chạy Fair-SOTA 2025–2026 (6 đối chứng bảng chính)

Để bảng so sánh chính trong bài báo **thuần 2024–2026 và công bằng tuyệt đối** (mọi mô hình đều hội tụ đúng `lr`/batch/loss của tác giả nhưng dùng chung dữ liệu `4,442 / 512 / 749`, `g4_metrics` độ phân giải gốc, Test `1,533` ảnh khóa 100%, và luật `Loss Gap < 0.10` & `Dice Gap < 0.10`), nhóm giữ lại `EMCAD-B2` (CVPR 2024) và `SAM2-UNet` (Visual Intelligence 2026) đã xong, và chạy **6 đối chứng** sau:

| Mã | Mô hình | Năm / Venue | Phụ trách | Cấu hình Fair-LR |
|---|---|---|---|---|
| `F01_EoMT` | EoMT (DINOv2-Large) | CVPR 2025 Highlight | **Toàn (`P`)** | `AdamW lr=1e-4` (LLRD 0.8), `batch 1×8`, FP16 + grad ckpt |
| `F02_SAM2_UNeXT` | SAM2-UNeXT (SAM2 + DINOv2-L) | arXiv 2025 | **Toàn (`P`)** | `AdamW lr=2e-4`, `batch 2×4`, FP16 |
| `F03_FocalTransNet` | FocalTransNet | 2025 | **Toàn (`P`)** | `AdamW lr=3e-4`, `batch 2×4`, FP16, `min_epochs=25` |
| `F04_MK_UNet` | MK-UNet (`315K` params) | ICCVW 2025 | **Thịnh (`F`)** | `AdamW lr=5e-4`, `batch 8×1`, FP16 |
| `F05_UGA_UNet` | UGA-UNet (+ MedSAM anchor) | BIBM 2026 | **Thịnh (`F`)** | `AdamW lr=3e-4`, `batch 4×2`, FP16 (anchor FP32) |
| `F06_Hyperbolic_UNet` | Hyperbolic U-Net | PMLR 2026 | **Thịnh (`F`)** | `RiemannianAdam lr=1e-3`, `batch 2×4`, FP32 |

## Lệnh chạy nhanh

- **Toàn (`P`):** `git pull` → mở `RUN_TEAM.cmd` chọn **`1`** (hoặc chạy lẻ: `RUN_TEAM.cmd -Action FairSOTA -Model <MÃ> -Role P`).
- **Thịnh (`F`):** `git pull` → mở `RUN_TEAM.cmd` chọn **`2`** (hoặc chạy lẻ: `RUN_TEAM.cmd -Action FairSOTA -Model <MÃ> -Role F`).
- **Lưu ý:** Toàn **dừng `S04` cũ** (`lr=6e-5`) và **không cần** `FocalTransNet_RESUME.zip` nữa. Mọi lượt đều tự resume qua `last.pt` và tự đóng gói `F0*_*_RESULT.zip` + `.zip.sha256` vào `runs/team_platform/upload/<P|F>/`.
