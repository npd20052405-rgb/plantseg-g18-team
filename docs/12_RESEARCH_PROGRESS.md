# Trạng thái bàn giao

| Nhóm | Trạng thái |
|---|---|
| Kiểm toán dữ liệu, benchmark, baseline, phân tích validation và các pilot phương pháp | Có artifacts lịch sử. Giữ nguyên các tệp gốc |
| Hợp nhất dự đoán mở rộng | Bảng lịch sử có 54 dòng. Phân biệt số cấu hình với lượt huấn luyện |
| Mask2Former và SAM2-UNet | Dùng bốn cache khóa hash cho giao thức giữ riêng và giao thức toàn Train |
| Hiệu chỉnh và phục hồi lỗi dựa trên đồng thuận | Phương pháp chính đã khóa. Kết quả 90 cấu hình chưa có |
| Sáu U-Net ResNet-34 | Chờ hai thành viên chạy CUDA preflight và huấn luyện |
| Tám bộ ước lượng lỗi | Chờ sáu checkpoint và bốn cache |
| Đối chứng công bố | EMCAD, PDFNet, MK-UNet xong. FocalTransNet có checkpoint epoch 13. Hyperbolic U-Net và UGA-UNet cần preflight |

Các bảng đã bàn giao gồm [54 kết quả hợp nhất](verified_validation/fusion_experiments_54.csv), [43 hàng đối chiếu Validation lịch sử](verified_validation/historical_validation.csv) và [sáu checkpoint của ba đối chứng đã hoàn thành](verified_validation/published_validation.csv).

Máy Duy dùng để quản lý lịch sử, đối chiếu checksum và bàn giao. Người có máy hoàn thành sớm và đủ tài nguyên nhận tổng hợp CUDA. Ba đối chứng dang dở phân công sau khi nhận thông số máy.
