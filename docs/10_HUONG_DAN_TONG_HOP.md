# Tổng hợp trên máy được giao

1. Đặt sáu cặp ZIP + SHA vào `incoming/packages/`. Đặt bốn cache chuyên gia nền đúng tên P-A.npy, P-B.npy, F-A.npy, F-B.npy trong `incoming/experts/`.
2. Chạy `RUN_TEAM.cmd -Action Collect` để xác minh receipt và hiển thị các gói còn thiếu.
3. Chạy `RUN_TEAM.cmd -Action Assemble`. Dùng một máy đủ VRAM và ít nhất 32 GiB trống. Đợi các job GPU khác trên máy kết thúc.
4. Kết quả mới ở `reports/team_cier_90/`. Có bảng chính, bảng theo kích thước tổn thương, dữ liệu theo ảnh ở các thư mục con và paired bootstrap. Nhóm 16 cấu hình mở rộng tái sử dụng các đầu vào đã khóa.

Phép đo đầy đủ tham số có thể dùng metadata. Latency, MAC/FLOP và throughput toàn hệ thống cần checkpoint gốc và benchmark trên thiết bị chung. Báo NA nếu chưa đo.
