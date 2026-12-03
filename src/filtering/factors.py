r"""Mô hình nhân tố ẩn / giảm chiều trước EASE: PCA, phân tích nhân tố (FA), thị trường bỏ-một (LOO).

Trên dữ liệu chuẩn hoá $\tilde X$ ($n \times p$), mỗi phương pháp ước lượng $m$ nhân tố chung
$F$ ($n \times m$) và hệ số tải $\Lambda$ ($p \times m$), rồi trả phần dư $U = \tilde X - F\Lambda^\top$.

* **PCA**: $F\Lambda^\top$ là xấp xỉ hạng $m$ tốt nhất; $U$ có hạng $p - m$ (suy biến).
* **FA**: $\tilde X = F\Lambda^\top + U$ với $U$ có hiệp phương sai chéo; $F = E[f \mid x]$ (Bartlett/hồi quy).
* **LOO**: với mã $j$, nhân tố thị trường $m_{-j,t} = \frac{1}{p-1}\sum_{i \ne j} \tilde x_{i,t}$
  (không chứa chính mã $j$), hồi quy OLS $\tilde x_j$ trên $m_{-j}$.

Số nhân tố mặc định: số trị riêng của ma trận tương quan vượt cận Marchenko–Pastur
$\lambda_+ = (1 + \sqrt{p/n})^2$.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

METHODS = ("pca", "fa", "loo")


def _standardize(wide: pd.DataFrame) -> pd.DataFrame:
    x = wide.dropna()
    return (x - x.mean()) / x.std(ddof=1)


def marchenko_pastur_count(wide: pd.DataFrame) -> int:
    r"""Số trị riêng của ma trận tương quan lớn hơn $\lambda_+ = (1+\sqrt{p/n})^2$ (tối thiểu 1)."""
    x = wide.dropna()
    n, p = x.shape
    eig = np.linalg.eigvalsh(np.corrcoef(x.to_numpy(dtype=float), rowvar=False))
    return max(1, int(np.sum(eig > (1 + np.sqrt(p / n)) ** 2)))


@dataclass(frozen=True)
class FactorResult:
    """Phần dư sau khi loại nhân tố chung (đơn vị: dữ liệu chuẩn hoá)."""

    method: str
    n_factors: int
    residuals: pd.DataFrame
    factors: pd.DataFrame
    loadings: pd.DataFrame
    explained: float
    resid_corr: pd.DataFrame
    rank: int


def _result(method: str, xs: pd.DataFrame, fitted: np.ndarray, factors: pd.DataFrame,
            loadings: pd.DataFrame) -> FactorResult:
    resid = pd.DataFrame(xs.to_numpy() - fitted, index=xs.index, columns=xs.columns)
    explained = float(1 - resid.to_numpy().var() / xs.to_numpy().var())
    rank = int(np.linalg.matrix_rank(resid.to_numpy(), tol=1e-8 * np.sqrt(len(resid))))
    return FactorResult(method, factors.shape[1], resid, factors, loadings, explained, resid.corr(), rank)


def pca_residuals(wide: pd.DataFrame, n_factors: int = 1) -> FactorResult:
    """Loại ``n_factors`` thành phần chính đầu tiên của dữ liệu chuẩn hoá."""
    xs = _standardize(wide)
    u, s, vt = np.linalg.svd(xs.to_numpy(), full_matrices=False)
    m = int(n_factors)
    scores = u[:, :m] * s[:m]
    cols = [f"PC{i + 1}" for i in range(m)]
    return _result("pca", xs, scores @ vt[:m], pd.DataFrame(scores, index=xs.index, columns=cols),
                   pd.DataFrame(vt[:m].T, index=xs.columns, columns=cols))


def fa_residuals(wide: pd.DataFrame, n_factors: int = 1, seed: int = 0) -> FactorResult:
    r"""Phân tích nhân tố (``sklearn``): phần dư $\tilde X - E[f \mid x]\Lambda^\top$."""
    from sklearn.decomposition import FactorAnalysis
    xs = _standardize(wide)
    fa = FactorAnalysis(n_components=int(n_factors), random_state=seed).fit(xs.to_numpy())
    scores = fa.transform(xs.to_numpy())
    cols = [f"F{i + 1}" for i in range(int(n_factors))]
    load = fa.components_.T
    return _result("fa", xs, scores @ load.T, pd.DataFrame(scores, index=xs.index, columns=cols),
                   pd.DataFrame(load, index=xs.columns, columns=cols))


def loo_market_residuals(wide: pd.DataFrame) -> FactorResult:
    r"""Hồi quy từng mã trên nhân tố thị trường bỏ-một $m_{-j}$ (trung bình các mã còn lại)."""
    xs = _standardize(wide)
    x = xs.to_numpy()
    n, p = x.shape
    total = x.sum(axis=1, keepdims=True)
    mkt = (total - x) / (p - 1)                       # cột j = trung bình các mã khác j
    fitted = np.empty_like(x)
    betas = np.empty(p)
    for j in range(p):
        design = np.column_stack([np.ones(n), mkt[:, j]])
        coef, *_ = np.linalg.lstsq(design, x[:, j], rcond=None)
        fitted[:, j] = design @ coef
        betas[j] = coef[1]
    names = list(xs.columns)
    factors = pd.DataFrame(mkt, index=xs.index, columns=[f"M_-{c}" for c in names])
    return _result("loo", xs, fitted, factors, pd.DataFrame({"beta": betas}, index=xs.columns))


def factor_residuals(wide: pd.DataFrame, method: str, n_factors: int | None = None) -> FactorResult:
    r"""Phần dư theo ``method`` $\in$ {"pca", "fa", "loo"}; ``n_factors`` None $\Rightarrow$ Marchenko–Pastur (bỏ qua với LOO)."""
    if method not in METHODS:
        raise ValueError(f"method phải thuộc {METHODS}")
    if method == "loo":
        return loo_market_residuals(wide)
    m = marchenko_pastur_count(wide) if n_factors is None else int(n_factors)
    return pca_residuals(wide, m) if method == "pca" else fa_residuals(wide, m)
