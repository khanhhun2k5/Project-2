---
name: bieu-do-chan-doan
description: Vẽ biểu đồ chẩn đoán giả định cho EASE / mô hình đuôi nặng trên dữ liệu HOSE (độc lập của nhiễu, biến thiên chính quy, cùng chỉ số đuôi, điều kiện von Mises, so sánh phương pháp lọc, ảnh hưởng biên độ giá). Dùng khi thêm hoặc sửa bất kỳ hình nào trong src/ease, src/diag_plots.py hoặc notebook/EASE; đảm bảo ký hiệu toán viết bằng LaTeX (mathtext), không dùng ký tự Unicode toán.
---

# Biểu đồ chẩn đoán (dự án Idea3)

## Bước 0
Nếu phiên có skill `scientific-figure-making` và `dataviz`, gọi chúng trước để lấy quy tắc chung về
bố cục và màu. Skill này bổ sung các quy ước riêng của dự án.

## 1. Quy tắc ký hiệu: luôn viết LaTeX
- Nhãn, tiêu đề, chú giải, chú thích bảng/hình: mathtext trong **chuỗi thô**, ví dụ
  `r"$\hat{\alpha}$ Hill đuôi trái"`. Không dùng ký tự Unicode toán.
- f-string có LaTeX: ghép chuỗi (`r"$I^{2}=" + f"{v:.0f}" + r"\%$"`) hoặc nhân đôi ngoặc `{{ }}`.
- Docstring có công thức: `r"""..."""` (công cụ: `python scripts/raw_latex_strings.py <file>`).
- Notebook markdown: `$...$` / `$$...$$` như LaTeX thường.

| Unicode | LaTeX | Unicode | LaTeX |
|---|---|---|---|
| α, γ, ν, τ, θ | `\alpha`, `\gamma`, `\nu`, `\tau`, `\theta` | ε | `\varepsilon` |
| Γ^L (đuôi trái) | `\Gamma^L` | Ψ | `\Psi` |
| α̂, θ̂, χ̂, ξ̂ | `\hat{\alpha}`, `\hat{\theta}`, `\hat{\chi}`, `\hat{\xi}` | x̄ | `\bar{x}` |
| ≥, ≤, ≈, ± | `\geq`, `\leq`, `\approx`, `\pm` | →, ∞ | `\to`, `\infty` |
| ⌊n^ν⌋ | `\lfloor n^{\nu} \rfloor` | X₁, x² | `X_1`, `x^{2}` |
| F̄(x) | `\bar F(x)` | ℓ(x) | `\ell(x)` |

## 2. Danh mục hình theo giả định → hàm có sẵn (`src/diag_plots.py`)
| Giả định | Hình | Hàm |
|---|---|---|
| Nhiễu độc lập theo thời gian | p-value Ljung–Box của $\hat\varepsilon$, $\hat\varepsilon^2$, ARCH-LM; $\hat\theta$ đuôi trái | `plot_noise_independence` (a, b) |
| Nhiễu độc lập chéo | heatmap $\hat\chi^L(0.95)$ phần dư, dấu * khi $p_{BH}<0.05$ | `plot_noise_independence` (c) |
| Biến thiên chính quy, cùng $\alpha$ | đường Hill, forest $\hat\alpha$ + $I^2$, kết luận RV | `plot_noise_regular_variation` |
| Mật độ tồn tại + von Mises | $\hat h(y)/\hat\alpha$ theo $\log y$, QQ mũ của $W_i$, p-value xu hướng/KS | `plot_von_mises` |
| So sánh phương pháp lọc | heatmap tỷ lệ đạt, $\bar{\hat\theta}$, $I^2$ | `plot_suite_comparison` |
| Đồng thuận thứ tự | heatmap Kendall $\tau$ | `plot_order_agreement` |

Dữ liệu cho các hình: `src.causal.assumptions.assumption_suite(data, name)` → `AssumptionSuite`.
Chỉ chẩn đoán trên **dữ liệu thật**; mọi kiểm định đuôi là **đuôi trái** (dự án chỉ dùng $\Gamma^L$).

## 3. Bố cục
- `apply_publication_style()`, `create_subplots`, nhãn panel `(a)(b)(c)` bằng `panel_label`.
- Màu: `PALETTE` trong `src/plotting.py`; kết luận RV dùng `VERDICT_COLORS`; ngưỡng 0.05 vẽ nét đứt xám.
- p-value: thang log, kẹp sàn $10^{-6}$. Heatmap: ghi số khi ma trận ≤ 15×15.
- Lưu qua `ReportWriter.save_figure(fig, "<bước>_<tên>", caption)`: PNG 300 dpi + PDF vector.
- Không nhắc biên độ ±7% trong hình/ghi chú, trừ notebook GARCH xử lý biên độ (04, mục 2) và notebook 05.

## 4. Kiểm tra cuối
```bash
python .claude/skills/bieu-do-chan-doan/scripts/check_math_labels.py src notebook --strings-only
python -m pytest test/test_assumptions.py -q
```
