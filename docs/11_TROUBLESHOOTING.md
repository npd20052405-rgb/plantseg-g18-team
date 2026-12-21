# Xử lý lỗi

- Mục 4 của launcher in trạng thái đã lưu. Nếu worker dừng, mở stderr được ghi trong `launcher.json`. Tìm nguyên nhân rồi mở launcher để resume.
- Hãy chạy từng job GPU trên cùng một máy. Launcher kiểm tra worker theo PID và thời điểm khởi chạy. Worker giữ khóa nghiên cứu khi chạy.
- SHA không khớp: tải lại đúng tệp từ nguồn chính thức hoặc yêu cầu gửi lại gói checksum. Tệp cũ vẫn được giữ để đối chiếu.
- GPU/CUDA hoặc VRAM không phù hợp: gửi kết quả kiểm tra máy cho Duy để điều phối sang máy còn lại. Giữ nguyên cấu hình khoa học.
- Checkpoint FocalTransNet đã xác minh dừng ở hết epoch 13. Khi chuyển máy, chạy lại từ đầu epoch 14. Không có checkpoint giữa epoch ở batch thứ 1.800.
