# Chạy đối chứng còn lại trên máy nhận

Duy kiểm tra hai báo cáo thiết bị trước khi giao: ưu tiên FocalTransNet trên máy có nhiều VRAM và đã xác minh reload từ gói RESUME. Hyperbolic U-Net cần HyPLL và FP32. UGA-UNet cần đủ đĩa cho MedSAM và uncertainty cache Train, đồng thời cần GPU phù hợp cho cả hai bước. Sau khi được phân công, có thể chạy từng đối chứng độc lập.

| Phương pháp | Lệnh trên máy nhận |
|---|---|
| FocalTransNet | `RUN_TEAM.cmd -Action Published -Model S06 -Role P` |
| Hyperbolic U-Net | `RUN_TEAM.cmd -Action Published -Model S04 -Role P` |
| Uncertainty-Guided Anchor U-Net | `RUN_TEAM.cmd -Action Published -Model S03 -Role P` |

Ví dụ dùng vai trò P của Toàn. Thịnh dùng vai trò F. Chỉ chạy phương pháp Duy đã giao trên máy mình.

FocalTransNet cần giải nén gói đã xác minh vào `incoming/FocalTransNet_RESUME/`. Bản checkpoint chuyển máy giữ identity cũ. Thông tin máy hiện tại được lưu riêng. Tác vụ tự kiểm tra commit và LICENSE của repository tác giả. Chỉ chuẩn bị uncertainty trên Train. Xem `runs/team_platform/comparators/` và `reports/team_published/` để bàn giao đối chứng.
