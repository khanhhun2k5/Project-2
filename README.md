# Đồ án II — Suy luận nhân quả ở đuôi phân phối lợi suất cổ phiếu HOSE

Đồ án khảo sát hệ số nhân quả đuôi, thuật toán EASE và hệ số vượt ngưỡng khi lợi suất bị chặn bởi biên độ giá. Các notebook kết hợp dữ liệu giao dịch ngày từ API biểu đồ DNSE với mô phỏng mô hình nhân quả cấu trúc, rồi xem xét vai trò của nhân tố thị trường VN-Index.

- [Mã Python](src/) gồm bộ tải dữ liệu, mô hình mô phỏng, bộ ước lượng và các hàm vẽ.
- [Notebook](notebooks/) gồm phân tích dữ liệu, hệ số đuôi khi bị chặn, phản ví dụ EASE, đồng vượt ngưỡng, độ bất định và bài toán năm chiều với VN-Index.
- [Dữ liệu OHLCV](data/raw/ohlcv/dnse_20130115_20261222/) là bộ đệm dùng trong các notebook.
- [Mã nguồn báo cáo](B%C3%A1o%20c%C3%A1o/Template/) và hình kết quả ([PNG](report/figures/) và [PDF](report/pdf/)) đi kèm các thực nghiệm.
- [Sơ đồ Graphify](graphify-out/graph.html) có thể tải về để mở trong trình duyệt. [Báo cáo Graphify](graphify-out/GRAPH_REPORT.md) liệt kê các cụm và mối liên kết.

## Chạy dự án

Cài thư viện trong môi trường Python rồi chạy các lệnh sau từ thư mục gốc.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter lab
```

Mở các notebook theo thứ tự 01–10. Để biên dịch báo cáo, xem [hướng dẫn LaTeX](B%C3%A1o%20c%C3%A1o/Template/README.md).
