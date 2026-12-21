# Giao thức thực nghiệm

- PlantSeg Leakage-Safe Extended, SHA-256 manifest nguồn `0b33c7976d5837bd4a73366ce4f5abb86383c1deb97971e61642c5c90c188a72`.
- 4.442 Train, 749 Original Validation, 512 Train-Monitor cố định. Test 1.533 ảnh khóa.
- **P** dùng hai Expert và Expert cục bộ học trên 3.110 ảnh. Chọn checkpoint Expert trên 444 ảnh nội bộ. 888 ảnh giữ ngoài Expert chia Meta-Fit, Meta-Calibration và Meta-Policy theo nhóm leakage.
- **F-fixed** dùng hai Expert toàn Train và Expert cục bộ của P. **F-full** dùng cả Expert nền và Expert cục bộ huấn luyện với toàn Train. Hai giao thức chuyển giao giữ nguyên bộ ước lượng lỗi, bộ hiệu chỉnh và policy học từ P.
- Dice và IoU tính trên mask tổn thương. Đánh giá ngưỡng 0,5, Loss = BCE + Soft Dice. Báo cáo tách best unrestricted và checkpoint Dice cao nhất có Loss Gap và Dice Gap đều nhỏ hơn 0,1.
- Mọi số liệu trong đợt này là Validation. Báo cáo riêng từng giao thức.
