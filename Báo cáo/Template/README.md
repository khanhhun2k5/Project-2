# Template Đồ án II (LaTeX)

Biên dịch, luôn chạy từ thư mục này (cần MiKTeX hoặc TeX Live, phông Times New Roman):

    latexmk -xelatex main.tex

Tệp trung gian nằm trong `build/`, xóa lúc nào cũng được.

**TeXstudio:** mở `main.tex` rồi bấm F5 (hoặc F6). Lần đầu TeXstudio hỏi có cho tệp này dùng lệnh `latexmk` không, chọn **Yes**; nó tự ghi thêm một dòng `document-id`, cứ để nguyên. Để bảng lỗi đọc được log: Options > Configure TeXstudio > Show Advanced Options > Build > Additional Search Paths > Log File, điền `build`. Cạnh PDF còn tệp `.synctex.gz`, dùng để nhảy qua lại giữa PDF và mã nguồn.

Trên Overleaf: chọn Compiler là XeLaTeX và tải lên bốn tệp phông Times New Roman, nếu không phông sẽ bị thay bằng TeX Gyre Termes.

## Cấu trúc thư mục

    Template/
    ├── thong-tin.tex          thông tin chung: tên đề tài, lớp, tháng nộp, gáy quyển
    ├── main.tex               thứ tự các phần, tùy chọn
    ├── bia-dong-quyen.tex     bìa liền khổ (bìa sau, gáy, bìa trước) để đưa tiệm in
    ├── phan-dau/              bia, nhan-xet, tom-tat (mặc định tắt), danh-muc
    ├── noi-dung/              mo-dau, chuong-1, chuong-2, chuong-3, ket-luan
    ├── phan-cuoi/             phu-luc.tex, tham-khao.bib
    ├── hinh/                  khung bìa, logo và hình của đồ án
    ├── dinh-dang/             doan2.sty (định dạng), ky-hieu.sty (gõ tắt ký hiệu toán)
    └── vi-du/                 tra cứu cách gõ hình, bảng, định lý, thuật toán, trích dẫn

Thêm chương: tạo `noi-dung/chuong-4.tex` rồi thêm `\input{noi-dung/chuong-4}` vào `main.tex`. Hình đặt trong `hinh/`, gọi bằng tên: `\includegraphics{ten-hinh}`.

Cần điền: `\TenDeTai`, `\TenLop`, `\ThangNam` trong `thong-tin.tex`. Trước khi nộp, đổi `\hienhuongdantrue` thành `\hienhuongdanfalse` để ẩn các đoạn hướng dẫn in nghiêng.

## In và đóng quyển

1. Hỏi tiệm in bề dày gáy, ghi vào `\DoDayGay` trong `thong-tin.tex` (quyển quá mỏng thì ghi `0mm`, gáy không có chữ).
2. Biên dịch `main.tex`, sau đó `latexmk -xelatex bia-dong-quyen.tex`.
3. In `bia-dong-quyen.pdf` trên một tờ liền khổ, giấy bìa mỏng, đúng kích thước 100%. In `main.pdf` từ trang bìa lót trở đi, một mặt, khổ A4.
4. Dán gáy bằng keo nhiệt; không dùng băng dính, không dập ghim.

Chữ gáy gồm: kỳ - ngành - họ tên - mã số sinh viên, đọc từ trên xuống. Toàn bộ template chỉ dùng màu đen trên nền trắng; hình tự chèn cũng nên là đen trắng.

## Cỡ chữ

| Thành phần | Cỡ | Ghi chú |
|---|---|---|
| Thân bài, tên bảng, tên hình | 13 | Quy định: 13 hoặc 14 |
| Mục (1.1) / tiểu mục (1.1.1) | 14 / 13, đậm | |
| Tên chương | 16, đậm | |
| Bìa: "ĐỒ ÁN II" / tên đề tài / phần còn lại | 24 / 20 / 14 | Mẫu của Khoa: 16 / 28 / 12–14; tên đề tài giảm còn 20 để đủ chỗ cho 2–3 dòng |

## Gõ tắt ký hiệu đậm

`\m` + tên ký hiệu: `\mx`, `\mX`, `\malpha`, `\mSigma`; `\mzero`, `\mone` cho vectơ 0 và 1. Dùng được cả ngoài `$...$` và làm chỉ số (`x_\mx`).

**Ngoại lệ:** `\mu` và `\mp` là lệnh gốc của LaTeX (chữ μ và dấu ∓). Vì vậy **u** đậm là `\muu`, **p** đậm là `\mpp`, μ đậm là `\mmu`.

Có thêm `\R \E \Prob \Var \Cov \argmin \argmax \T` (chuyển vị) và `\indep \nindep \Do \Pa \Ch` cho nhân quả.

## Căn cứ định dạng

| Quy định của Khoa (MI.QĐ10.2) | Trong template |
|---|---|
| 2.1: A4 một mặt, Times New Roman 13–14, giãn dòng 1,5 | Cỡ 13, giãn dòng bằng "1,5 lines" của Word |
| 2.1: lề trên 3,5; dưới 3; trái 3,5; phải 2 cm; số trang ở giữa | Đúng như vậy, số trang ở cuối trang |
| 2.2: trang 1 là nhận xét của giảng viên | Bìa và bìa lót không tính số trang |
| 1.1: lời cảm ơn ở cuối phần Mở đầu | Có sẵn mục |
| PL1: tài liệu tham khảo theo ngôn ngữ, theo ABC | Tự động theo `langid` |
| PL4: số hiệu tối đa 3 chữ số; định lý, hình, bảng, công thức đánh số theo chương | Tự động |
| PL4: tên bảng ở trên, tên hình ở dưới; trích dẫn `[3], [5]` | Lệnh `\cite{a,b}` tự tách ngoặc |

PL4–PL6 vốn dành cho đồ án tốt nghiệp; template áp dụng cả cho Đồ án II vì chặt hơn.

Tiêu chuẩn tham khảo (chỉ áp dụng khi không trái quy định của Khoa): ISO 7144:1986 (trình bày luận văn), ISO 2145:1978 (đánh số chương mục), ISO 690:2021 (thông tin thư mục), ISO 80000-2:2019 (ký hiệu toán: vectơ, ma trận in đậm nghiêng). Khác biệt: ISO 7144 yêu cầu có tóm tắt và tính cả trang bìa vào số trang; quy định của Khoa không yêu cầu tóm tắt và lấy trang nhận xét làm trang 1.

## Nguồn hình

`hinh/khung-bia.pdf` được vẽ lại dạng vector từ ảnh khung bìa. `hinh/logo-hust.pdf` là logo đen trắng trong tệp quy định MI.QĐ10.2, vẽ lại dạng vector.
