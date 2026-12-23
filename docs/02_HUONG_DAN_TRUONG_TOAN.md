# Nguyễn Viết Trường Toàn

Ba mô hình cục bộ `P-L0`, `P-L1`, `P-L2` đã hoàn thành. Lượt hiện tại chỉ chạy **3 đối chứng quốc tế còn lại** theo thứ tự `S06` (FocalTransNet, resume từ epoch 14) → `S04` (Hyperbolic U-Net) → `S03` (UGA-UNet). Không chạy lại `P-L0/P-L1/P-L2`.

1. Chạy `git pull` trong thư mục repo đã clone.
2. Đặt tệp Duy gửi `FocalTransNet_RESUME.zip` (kèm `.zip.sha256` nếu có, hoặc thư mục đã giải nén `FocalTransNet_RESUME/`) vào `incoming/`. Chương trình sẽ tự kiểm tra SHA-256 và giải nén nếu là tệp ZIP.
3. Mở `RUN_TEAM.cmd`, chọn **1** để bắt đầu (hoặc **5 → 1** để tiếp tục nếu gián đoạn).
4. Mục **4** xem tiến độ (file trạng thái hàng đợi tại `runs/g18_team/P/toan_queue/status.json`). Mục **6** kiểm tra và đóng gói lại các kết quả đã hoàn thành.
5. Khi xuất hiện `READY_TO_UPLOAD`, tải lên đủ 3 cặp `*_RESULT.zip` và `.zip.sha256` từ `runs/team_platform/upload/P/` theo [hướng dẫn Google Drive](04_HUONG_DAN_BAN_GIAO.md).
