# Robot Path Planning on 2D Grids: MPMGA vs. A* and Theta*

## 1. Cấu trúc mã nguồn và tài nguyên tái lập

* `config.yaml`: Tệp cấu hình toàn bộ tham số thực nghiệm (kích thước lưới `64x64`, `128x128`, `256x256`, số lượt chạy lặp `30` lần, hạt giống ngẫu nhiên `seed`, trọng số hàm mục tiêu đa tiêu chí và tham số quần thể MPMGA / `SGA_Base`).
* `requirements.txt`: Danh sách thư viện Python và phiên bản cần thiết để chạy dự án.
* `run.py`: Script chạy toàn bộ quy trình thực nghiệm (tinh chỉnh tham số độc lập, đánh giá trên tập chuẩn MovingAI, đo lường hiệu năng/bộ nhớ và xuất các bảng dữ liệu CSV).
* `make_plots.py`: Script đọc dữ liệu từ thư mục `results/` để tự động vẽ và xuất toàn bộ đồ thị đánh giá.
* `src/`: Thư mục chứa mã nguồn lõi:
  * `grid_map.py`: Biểu diễn bản đồ lưới 2D, đọc định dạng `.map`/`.scen` của MovingAI và tính bản đồ khoảng cách an toàn (Euclidean Distance Transform).
  * `geometry.py`: Các hàm hình học, khoảng cách Octile, kiểm tra đường ngắm thẳng Bresenham (Line-of-Sight) và tính các chỉ số chất lượng đường đi.
  * `astar.py`: Cài đặt thuật toán A* chuẩn (8 hướng, Octile heuristic).
  * `theta_star.py`: Cài đặt thuật toán Basic Theta* (tìm kiếm góc bất kỳ - Any-angle).
  * `ga_planner.py`: Cài đặt MPMGA (đa quần thể di cư vòng tròn, đột biến phân hóa, lai ghép 1 điểm/2 điểm, xóa vòng lặp $O(L)$ và cắt tỉa tầm nhìn thẳng) cùng biến thể cơ sở `SGA_Base`.
* `test/test_core.py`: Bộ kiểm thử đơn vị (`pytest`) xác minh tính hợp lệ của đường đi, tránh va chạm và tính đúng đắn của các toán tử.
* `data/`: Dữ liệu bản đồ chuẩn MovingAI (`16room_000.map`, `random512-20-0.map` cùng tệp kịch bản `.scen`).
* `results/`: Thư mục lưu trữ toàn bộ kết quả đầu ra  và thư mục biểu đồ `results/figures/`.

## 2. Cài đặt môi trường (`requirements.txt`)

Mở Terminal tại thư mục gốc của dự án và thực hiện các bước sau để tạo môi trường độc lập và cài đặt thư viện:

**Trên Windows:**
```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv test_env
test_env\Scripts\activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Chạy kiểm thử đơn vị
python -m pytest -v

# 4. Chạy thực nghiệm và sinh các bảng dữ liệu
python run.py

# 5. Sinh toàn bộ đồ thị
python make_plots.py

# (Tùy chọn) Thoát môi trường ảo test_env sau khi chạy xong
deactivate
```