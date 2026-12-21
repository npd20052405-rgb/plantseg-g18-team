# Consensus-Informed Error Recovery

Mask2Former và SAM2-UNet cung cấp hai bản đồ xác suất. Cùng lấy trung bình xác suất làm dự đoán nền (p_0). Mặt nạ nền là (h_0=[p_0\geq0.5]). Mạng U-Net ResNet-34 cung cấp xác suất từ toàn ảnh và ô ảnh cục bộ.

Gọi (D) là các pixel hai mạng nền dự đoán khác nhau. Gọi (C) là những pixel ngoài (D) mà ít nhất một dự đoán cục bộ khác (h_0). CIER dùng miền ứng viên (D\cup C), có thể khảo sát tác động riêng của từng miền.

Mạng ước lượng lỗi theo trạng thái có hai đầu ra cho (h_0=0) và (h_0=1). Lấy đầu ra theo chính trạng thái dự đoán, hiệu chỉnh xác suất lỗi (r) trên Meta-Calibration và khóa ngưỡng τ trên Meta-Policy. Với biến thể chính định trước, chỉ sửa pixel trong (D\cup C) nếu (r>\tau). Xác suất sau sửa là \(1-\min(r,0.95)\) khi (h_0=1), hoặc \(\min(r,0.95)\) khi (h_0=0). Dự đoán nền được giữ bên ngoài miền sửa. Phép so sánh chính kiểm tra số lỗi sửa được, số lỗi mới và chỉ số phân đoạn.

Cơ chế giới hạn miền sửa giúp định lượng lỗi nào có thể sửa. Nếu các Expert cùng sai và mạng cục bộ không tạo xung đột, pixel đó nằm ngoài miền ứng viên. Đây là giả thuyết nghiên cứu, chưa có cơ sở tuyên bố vượt các phương pháp hiện có.
