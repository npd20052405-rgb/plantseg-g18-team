# Các phương pháp đối chứng

| Đối chứng | Tình trạng đã kiểm kê | Điểm khác trong huấn luyện |
|---|---|---|
| SegFormer-B0, U-Net ResNet-50, DeepLabV3+/ResNet-50, SegFormer-B2, Mask2Former/Swin-Tiny, SAM2-UNet | Có kết quả lịch sử | Giữ cấu hình và checkpoint lịch sử |
| Efficient Multi-scale Convolutional Attention Decoding | Hoàn thành | Giữ decoder và loss gốc đã dùng |
| PDFNet độc lập của ALDNet | Hoàn thành | Ảnh RGB đầy đủ, loss cross-entropy hai lớp |
| Multi-Kernel Lightweight U-Net | Hoàn thành | Loss cấu trúc cho đầu ra chính |
| FocalTransNet | Dở | Cấu hình thích nghi ISIC2018. Loss 0,8 cross-entropy cộng 0,2 Dice mẫu số bình phương |
| Hyperbolic U-Net | Chờ CUDA preflight | RiemannianAdam, curvature học được, Dice + Focal, FP32 |
| Uncertainty-Guided Anchor U-Net | Chờ cache Train và CUDA preflight | Cross-entropy, Dice, Boundary Anchoring và MedSAM |

Các đối chứng hợp nhất gồm Equal Soft Voting hai mạng, các trung bình xác suất ba mạng, hard substitution, và Direct Segmentation Stacking. Xem mô tả trong registry.
