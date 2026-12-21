# Ablation Study

Registry 30 cấu hình áp dụng với từng giao thức P, F-fixed và F-full. CIER chính được định trước là **R20 — ước lượng lỗi có điều kiện theo trạng thái trên hợp của miền bất đồng và xung đột đồng thuận**. So sánh với Soft Voting, đối chứng dùng thêm mạng cục bộ, mạng dự đoán trực tiếp, cùng các biến thể bỏ điều kiện trạng thái, bỏ hiệu chỉnh, thay miền ứng viên hoặc thay ngưỡng.

Xem [danh sách 90 cấu hình](CIER_REGISTRY.csv). Các dòng là kế hoạch đo. Tám bộ ước lượng được fit một lần. Các cấu hình thiếu đầu vào hợp lệ được ghi BLOCKED. Các khoảng tin cậy chính dùng paired bootstrap theo nhóm leakage trên cùng ID Validation, không diễn giải thành độ biến động giữa các seed.
