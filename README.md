# PlantSeg G18 — Phiên bản huấn luyện theo nhóm

## Chạy nhanh trên Windows

Clone nhánh bàn giao của repo Private rồi mở `RUN_TEAM.cmd`. Chọn **3** để kiểm tra máy. Chọn **1** nếu là Nguyễn Viết Trường Toàn hoặc **2** nếu là Võ Bạch Kim Thịnh. Khi cần tiếp tục, mở lại launcher và chọn **5**. Khi xuất hiện READY_TO_UPLOAD, gửi cả ZIP và checksum theo hướng dẫn.

[Bắt đầu](docs/01_QUICK_START.md) · [Hướng dẫn Toàn](docs/02_HUONG_DAN_TRUONG_TOAN.md) · [Hướng dẫn Thịnh](docs/03_HUONG_DAN_KIM_THINH.md) · [Bàn giao Drive](docs/04_HUONG_DAN_BAN_GIAO.md)

## Nghiên cứu và thực nghiệm

PlantSeg được dùng để phân đoạn nhị phân tổn thương thực vật. Vùng tổn thương nhỏ và rời rạc có thể bị bỏ sót dù mô hình đạt Dice tốt trên toàn tập. **Consensus-Informed Error Recovery (CIER)** kiểm chứng liệu bất đồng giữa Mask2Former và SAM2-UNet, cùng bằng chứng cục bộ từ U-Net ResNet-34, có giúp phát hiện và sửa lỗi một cách chọn lọc hay không.

```mermaid
flowchart LR
    RGB[Ảnh thực vật] --> A[Mask2Former]
    RGB --> B[SAM2-UNet]
    RGB --> L[U-Net ResNet-34 toàn ảnh và ô cục bộ]
    A --> M[Bất đồng và xung đột đồng thuận]
    B --> M
    L --> M
    M --> H[Ước lượng lỗi và hiệu chỉnh]
    H --> C[Sửa có chọn lọc]
```

[Giao thức](docs/05_EXPERIMENT_PROTOCOL.md) · [Công thức CIER](docs/06_PROPOSED_METHOD_CIER.md) · [Các đối chứng](docs/07_BASELINE_METHODS.md) · [Ablation Study](docs/08_ABLATION_STUDY.md) · [Registry 90 cấu hình](docs/CIER_REGISTRY.csv)

[Công bằng và tái lập](docs/09_REPRODUCIBILITY_AND_FAIRNESS.md) · [Tổng hợp](docs/10_HUONG_DAN_TONG_HOP.md) · [Xử lý lỗi](docs/11_TROUBLESHOOTING.md) · [Tiến độ](docs/12_RESEARCH_PROGRESS.md) · [Chạy đối chứng còn lại](docs/13_PUBLISHED_MEMBER_RUNS.md)

Sáu mạng cục bộ và tám bộ ước lượng lỗi chưa có kết quả. 90 cấu hình gồm 30 cấu hình mỗi giao thức. Nhánh bàn giao giữ nguyên bản khóa huấn luyện trước đó và ghi báo cáo mở rộng riêng.

Repo chứa mã, cấu hình, split phát triển và kiểm chứng hash. Benchmark nguồn là PlantSeg Leakage-Safe Extended. Tập phát triển dùng đúng 4.442 Train, 749 Validation và 512 Train-Monitor. Test 1.533 ảnh vẫn khóa. Manifest public chỉ chứa Train và Validation, trích từ manifest nguồn đã khóa.

## Phân công

| Thành viên | Nhóm chạy | Dữ liệu tối ưu và chọn checkpoint |
|---|---|---|
| Nguyễn Viết Trường Toàn (`P`) | **Hiện tại: 3 Fair-SOTA 2025 nặng** (`F01_EoMT`, `F02_SAM2_UNeXT`, `F03_FocalTransNet` — mục **1** trong `RUN_TEAM.cmd`). *(Đã xong `P-L0..P-L2`; dừng `S04` cũ.)* | 4.442 Train / 512 Monitor / 749 Val, Test 1.533 khóa. Luật chọn `Loss Gap < 0.10 & Dice Gap < 0.10`. |
| Võ Bạch Kim Thịnh (`F`) | **Hiện tại: 3 Fair-SOTA 2025–2026 nhẹ hơn** (`F04_MK_UNet`, `F05_UGA_UNet`, `F06_Hyperbolic_UNet` — mục **2** trong `RUN_TEAM.cmd`). *(Đã xong `F-L0..F-L2`.)* | 4.442 Train / 512 Monitor / 749 Val, Test 1.533 khóa. Luật chọn `Loss Gap < 0.10 & Dice Gap < 0.10`. |
| Nguyễn Phạm Duy | Phương pháp đề xuất `G20 MorphoSphere-v2`, tổng hợp bảng chính & điều phối | Dữ liệu và khóa đánh giá giữ nguyên tuyệt đối. |

Thành viên 1 hoặc 2 nhận lại sáu checkpoint đã kiểm chứng để chạy tám Error Estimator, hiệu chỉnh và đánh giá tập trung. Chỉ bộ P held-out cấp prediction cho việc học estimator. Bộ F dùng để kiểm tra chuyển giao.

## Cài trên Windows với NVIDIA CUDA

Từ thư mục repo, tạo môi trường Python 3.11. Bản huấn luyện dùng Torch 2.7.1 và Torchvision 0.22.1, CUDA wheel 11.8. Nếu thiết bị không chạy được đúng bản này, báo lại để nhóm thống nhất môi trường trước khi bắt đầu lượt đo.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch_g18_team_assets.ps1
```

Tệp ZIP PlantSeg được tải trực tiếp từ [Zenodo](https://zenodo.org/records/17719108). Proof của ảnh, split và trọng số ImageNet được kiểm tra trước khi train. Giữ nguyên ZIP. Chỉ đọc ảnh và mask thuộc các split được phép.

## Chạy và bàn giao

Mở [Notebook 18e](notebooks/18e_G18_Team_Training.ipynb) trong VS Code và chọn đúng nhóm P hoặc F. Có thể chạy tương đương bằng PowerShell.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m src.plantseg.g18_team --protocol P --mode check
.\.venv\Scripts\python.exe -X utf8 -B -m src.plantseg.g18_team --protocol P --mode smoke
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_g18_team.ps1 -Protocol P
```

Thành viên 2 thay P bằng F. Launcher lưu PID và log, tiếp tục được từ checkpoint cuối. Trước khi báo hoàn thành, worker tạo receipt SHA-256 cho config, bảng từng epoch, báo cáo Validation và hai checkpoint tốt nhất.

Gửi riêng thư mục từng mô hình trong `runs/g18_team/<P hoặc F>/`, gồm các tệp có trong `handoff.json` và chính receipt. Giữ `last.pt` ở máy huấn luyện để resume. Dữ liệu, checkpoint và cache để ngoài GitHub.

Người tổng hợp đặt các thư mục `P-L0` đến `F-L2` trong `incoming/`. Khi có bốn cache G17 chuyển riêng, đặt tên `P-A.npy`, `P-B.npy`, `F-A.npy`, `F-B.npy`. Hash bắt buộc được ghi trong `team/inputs/expert_caches.json`.

```powershell
.\RUN_TEAM.cmd -Action Collect
.\RUN_TEAM.cmd -Action Assemble
```

Lệnh thứ hai thực hiện tập trung bước tạo cache Local Expert, fit H0–H7 và tổng hợp các protocol. Nó dùng lại sáu checkpoint đã nhận. Tác vụ dài nên khởi chạy độc lập trên máy người tổng hợp.

## Quy tắc so sánh

- Cùng phiên bản repo, manifest nguồn, Monitor, seed 42, trọng số đầu vào ImageNet-1K, input 512×512, preprocessing và evaluator. Batch vật lý đóng băng **1**, tích lũy **8**, CUDA FP16. Smoke phải đạt trước. Khác GPU có thể tạo sai số số học dù cấu hình giống nhau.
- Cùng optimizer, LR (6	imes 10^{-5}), weight decay 0,01, warmup 3, cosine, tối đa 60 epoch, patience 10. Giữ khác biệt nghiên cứu L0 global, L1 mixed và L2 component-weighted.
- Chọn Dice cao nhất trong các epoch có đồng thời **Loss Gap < 0,1 và Dice Gap < 0,1**. Hòa chọn epoch sớm. Giữ riêng best Validation và best gap-constrained. Đánh giá F giữ nguyên estimator học ở P.
- Báo GPU, phiên bản thư viện, thời gian và VRAM theo từng máy. Dice/IoU/BF1 dùng chung evaluator. Latency và VRAM giữa GPU khác loại chỉ trình bày theo thiết bị. Khi cần bảng hiệu năng phần cứng đối chiếu trực tiếp, đo lại trên một GPU chung.
- Dùng một seed, không 5-fold hay mở Test.
