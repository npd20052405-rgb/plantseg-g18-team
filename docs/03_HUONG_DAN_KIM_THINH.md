# Võ Bạch Kim Thịnh — Fair-SOTA 2025–2026 (3 mô hình nhẹ hơn, Role `F`)

> **Lưu ý:** Các bản `F-L0, F-L1, F-L2` đã xong và không cần chạy lại.

Lượt mới chạy **công bằng theo cấu hình gốc tác giả** (cùng luật `Loss Gap < 0.10` & `Dice Gap < 0.10`, Test `1.533` ảnh khóa 100%) theo thứ tự:

1. **`F04_MK_UNet`** — MK-UNet (*ICCVW 2025*, siêu nhẹ `315K` tham số, `lr=5e-4`, `batch 8×1`)
2. **`F05_UGA_UNet`** — UGA-UNet (*BIBM 2026*, `lr=3e-4`, `batch 4×2` + MedSAM uncertainty chỉ trên Train)
3. **`F06_Hyperbolic_UNet`** — Hyperbolic U-Net (*PMLR 2026*, `RiemannianAdam lr=1e-3`, `batch 2×4`, FP32)

## Cách chạy (chỉ 3 bước)

1. Mở terminal trong thư mục repo `plantseg-g18-team` và chạy `git pull`.
2. Mở **`RUN_TEAM.cmd`**, chọn **`2`** để bắt đầu (nếu gián đoạn thì chọn **`5 → 2`** để resume từ epoch đang dở).
   - Muốn chạy lẻ từng bài: `RUN_TEAM.cmd -Action FairSOTA -Model F04_MK_UNet -Role F` (thay tên bài tương ứng).
3. Xem tiến độ bằng mục **`4`** (trạng thái lưu tại `runs/g18_team/F/thinh_queue/status.json`). Khi thấy **`READY_TO_UPLOAD`**, tải **3 cặp** `F0*_*_RESULT.zip` và `.zip.sha256` trong `runs/team_platform/upload/F/` lên thư mục Google Drive của Thịnh.

> **Yêu cầu thêm:** Chương trình tự tải trọng số `MedSAM` (cho `F05_UGA_UNet`) và tự cài `team-hyperbolic-requirements.txt` (`hypll`, `kornia`) trước khi chạy `F06_Hyperbolic_UNet`.
