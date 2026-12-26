# Nguyễn Viết Trường Toàn — Fair-SOTA 2025 (3 mô hình nặng, Role `P`)

> **Lưu ý:** Toàn **dừng hẳn `S04` bản cũ (`lr=6e-5`)** — không cần chạy lại `P-L0/P-L1/P-L2` hay `S03/S06` cũ nữa, và **không cần** `FocalTransNet_RESUME.zip` nữa.

Lượt mới chạy **công bằng theo cấu hình gốc tác giả** (cùng luật `Loss Gap < 0.10` & `Dice Gap < 0.10`, Test `1.533` ảnh khóa 100%) theo thứ tự:

1. **`F01_EoMT`** — EoMT (*CVPR 2025 Highlight*, DINOv2-Large, LLRD 0.8, `lr=1e-4`, `batch 1×8`, grad checkpointing)
2. **`F02_SAM2_UNeXT`** — SAM2-UNeXT (*arXiv 2025*, SAM2 Hiera-L + DINOv2-L pretrained, `lr=2e-4`, `batch 2×4`)
3. **`F03_FocalTransNet`** — FocalTransNet (*2025*, train mới Fair-LR `lr=3e-4`, `batch 2×4`, `min_epochs=25`)

## Cách chạy (chỉ 3 bước)

1. Mở terminal trong thư mục repo `plantseg-g18-team` và chạy `git pull`.
2. Mở **`RUN_TEAM.cmd`**, chọn **`1`** để bắt đầu (nếu gián đoạn thì chọn **`5 → 1`** để resume từ epoch đang dở).
   - Muốn chạy lẻ từng bài: `RUN_TEAM.cmd -Action FairSOTA -Model F01_EoMT -Role P` (thay tên bài tương ứng).
3. Xem tiến độ bằng mục **`4`** (trạng thái lưu tại `runs/g18_team/P/toan_queue/status.json`). Khi thấy **`READY_TO_UPLOAD`**, tải **3 cặp** `F0*_*_RESULT.zip` và `.zip.sha256` trong `runs/team_platform/upload/P/` lên thư mục Google Drive của Toàn.

> **Yêu cầu thêm:** Chương trình tự tải trọng số `SAM2 Hiera-L` (~898 MB), `DINOv2-L` qua `timm` và tự cài `hydra-core==1.3.2`, `iopath` nếu chưa có.
