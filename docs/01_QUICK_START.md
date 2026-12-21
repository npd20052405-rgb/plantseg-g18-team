# Bắt đầu trên máy thành viên

1. Đăng nhập GitHub bằng tài khoản đã được cấp quyền và clone repo. Dùng nhánh bàn giao được Duy gửi.
2. Mở `RUN_TEAM.cmd`. Chọn **3** để kiểm tra môi trường. Chọn **1** nếu là Toàn, **2** nếu là Thịnh.
3. Launcher tạo môi trường Python 3.11 riêng, kiểm tra NVIDIA, tải PlantSeg và trọng số ResNet34 theo checksum. Worker chạy độc lập và kiểm tra CUDA trước khi train.
4. Mục **4** hiển thị trạng thái. Mục **5** tiếp tục bằng checkpoint trên máy. Giữ máy thức trong khi chạy.
5. Mục **6** kiểm tra file kết quả. Upload cặp ZIP và SHA-256 theo [quy trình bàn giao](04_HUONG_DAN_BAN_GIAO.md).

CUDA smoke test thực hiện trên máy thành viên. Có thể mở Notebook 18e trong VS Code nếu muốn xem bằng notebook. Chọn kernel Python của `.venv`.
