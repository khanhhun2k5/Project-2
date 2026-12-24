# Biên dịch bằng XeLaTeX + biber: latexmk main.tex
$pdf_mode = 5;
$xelatex = 'xelatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
# Dùng đường dẫn tương đối: biber trên Windows không mở được đường dẫn tuyệt đối có "Đồ án II"
$normalize_names = 0;
$out_dir = '.';
$aux_dir = 'build';        # tệp trung gian để riêng, PDF ở thư mục chính
$emulate_aux = 1;
$biber = 'biber %O %B';
