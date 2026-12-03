# EDA — Cổ phiếu HOSE & VN-Index (2014–2026)

Chạy theo thứ tự (mỗi notebook gọi hàm trong `src/pipeline.py`, không lặp code):

| Notebook | Bước | Đầu ra chính |
|---|---|---|
| `01_tu_dien_du_lieu` | (1) Từ điển dữ liệu | `01_*` |
| `02_ho_so_du_lieu` | (2) Hồ sơ dữ liệu: chất lượng, độ phủ, đối chiếu chéo | `02_*` |
| `03_tien_xu_ly` | (3) Tiền xử lý → `data/processed/*.parquet` | `03_*` |
| `04_phan_tich_kham_pha` | (4) Thống kê mô tả và phân phối, mùa vụ và xu hướng, phân tích đa biến, kiểm định phần đuôi (ngày, tuần), phụ thuộc cực trị đa biến (ξ GPD, Hill, χ(u), đồng vượt ngưỡng, extremogram, α̂ trượt) | `04a_*` … `04e_*` |
| `05_tong_hop_bao_cao` | (5) Báo cáo PDF gộp | `EDA_report.pdf` |

Đầu ra: hình PNG `report/figure/eda/`, PDF `report/pdf/eda/`, bảng CSV + LaTeX `report/table/eda/`.

Mọi phân tích dùng biến gốc (lợi suất log), không lọc phần dư.

Chạy toàn bộ bằng dòng lệnh (tại thư mục gốc): `python -m src.run_eda` (~4 phút).
Test: `python -m pytest test -q`.
