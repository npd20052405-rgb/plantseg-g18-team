# Công bằng và tái lập

Sáu mạng cục bộ giữ seed 42, đầu vào 512×512, batch vật lý 1, tích lũy 8, AdamW với learning rate 6e-5 và weight decay 0,01, warmup 3, cosine, tối đa 60 epoch và patience 10. Dùng FP16 nếu cấu hình máy hỗ trợ. Môi trường sai phiên bản bị chặn. So sánh cùng evaluator và tập Monitor cố định.

Metadata máy ghi GPU, VRAM, driver, RAM, CPU, bản CUDA, PyTorch, Torchvision, cuDNN, precision, cờ TF32 và deterministic, commit và hash study lock. Khoảng thời gian/VRAM thuộc thiết bị ghi trong từng run. Phép đo latency và throughput so sánh trực tiếp cần cùng GPU và precision. Cache đọc từ đĩa không đại diện cho tốc độ forward của toàn hệ thống.

Sau khi có một checkpoint U-Net ResNet-34 dùng chung, chạy trên mỗi máy thành viên `python -m src.plantseg.team_parity replay <thu-muc-receipt> <may.npz>`. Sau đó chạy `python -m src.plantseg.team_parity compare <may-1.npz> <may-2.npz>` để đo sai khác logit và tỷ lệ pixel đổi nhãn. Tệp replay dùng tám ảnh Train-Monitor cố định và bàn giao nội bộ.
