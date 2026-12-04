r"""Khôi phục hệ số và hệ số đuôi nhân quả của lợi suất GỐC $X$ từ SEM ước lượng trên phần dư chuẩn hoá $Z$.

Mô hình: $X_{jt} - \mu_j = \sigma_{jt} Z_{jt}$ và $Z = \mathbf 1 c^\top + ZB + \varepsilon$ (``B``: hàng = nguyên nhân).

* $\beta^X_{ij,t} = \beta^Z_{ij}\,\sigma_{jt}/\sigma_{it}$ (``beta_x_path``) và các cách tổng hợp theo thời gian
  (``beta_x_aggregate``).
* **Không** dùng tái dựng bằng $\hat\varepsilon$ gốc để tính $\Gamma^X$: khi đó $\hat X \equiv X$ (đồng nhất thức, chỉ
  dùng làm test). ``model_implied_gamma`` hoán vị độc lập từng cột của $\hat\varepsilon$ để áp đặt nhiễu độc lập
  của SCM.
* $\Gamma^L$ lý thuyết (single big jump) có xử lý dấu (``theoretical_gamma``) được tính từ SCM trên $Z$.
  Trước khi kiểm duyệt, phép đổi vị trí và co giãn dương cố định theo từng biến giữ nguyên thứ hạng.
  Co giãn thay đổi theo thời gian có thể đổi phụ thuộc đuôi chung, kể cả khi $\sigma$ có đuôi nhẹ.
  Quy ước dấu là mở rộng do dự án suy ra (không phải mệnh đề nguyên văn của Gnecco et al.), được kiểm bằng mô phỏng.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..core.parallel import spawn_seeds
from .assumptions import lower_tail_hill
from .ease import causal_tail_matrix, ease_order_from_matrix
from .sem_regression import SemFit

# Quy tắc dominance (``dominant_only``): đuôi nhẹ hơn đuôi nặng nhất của cột quá ngần này bị loại. Đây là HIỆU CHỈNH
# MẪU HỮU HẠN mang tính heuristic, KHÔNG phải kết quả tiệm cận: về lý thuyết (n -> vô cùng) số hạng có chỉ số đuôi
# lớn hơn dù chỉ một chút cũng bị số hạng đuôi nặng nhất lấn át hoàn toàn (trọng số -> 0); ở mẫu hữu hạn (k ~ sqrt(n)),
# hai đuôi chênh dưới ~0.25 không phân biệt được bằng Hill nên vẫn được giữ, còn chênh lớn hơn thì loại. Ngưỡng 0.25
# được chọn theo mô phỏng (T-R07), không có bảo đảm tổng quát.
DOMINANCE_MARGIN = 0.25


def total_effects(B: np.ndarray) -> np.ndarray:
    r"""Ma trận tác động tổng $A = (I - B)^{-1}$; $A_{hi}$ là tác động tổng của nhiễu $h$ lên biến $i$."""
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("B phải là ma trận vuông")
    return np.linalg.inv(np.eye(B.shape[0]) - B)


def sem_noise(data: pd.DataFrame, fit: SemFit) -> pd.DataFrame:
    r"""Nhiễu cấu trúc $\hat\varepsilon = Z - \mathbf 1 c^\top - ZB$ (kiểm lại từ dữ liệu và ``fit``)."""
    z = data.to_numpy(dtype=float)
    eps = z - fit.intercept.to_numpy() - z @ fit.B.to_numpy()
    return pd.DataFrame(eps, index=data.index, columns=data.columns)


def tail_constants(eps: pd.DataFrame, k: int | None = None, alpha: float | None = None) -> pd.DataFrame:
    r"""Chỉ số đuôi (Hill) và hằng số đuôi của nhiễu: $P(\varepsilon_h < -x) \approx c^-_h x^{-\alpha}$.

    $k_c = \lfloor n^{0.5}\rfloor$ (mặc định) thống kê thứ tự lớn nhất của $-\varepsilon$ (trái) và $\varepsilon$
    (phải). $\alpha$ chung (``attrs["alpha"]``) = trung vị mọi $\hat\alpha$ nếu không truyền vào;
    $\hat c = (k_c/n)\,u_{(k_c)}^\alpha$ với $u_{(k_c)}$ là thống kê thứ tự thứ $k_c$."""
    x = eps.to_numpy(dtype=float)
    n, p = x.shape
    kc = int(np.floor(n ** 0.5)) if k is None else int(k)
    if not 1 <= kc < n:
        raise ValueError("k phải thuộc [1, n)")
    a_low = np.array([lower_tail_hill(x[:, j], kc) for j in range(p)])
    a_up = np.array([lower_tail_hill(-x[:, j], kc) for j in range(p)])
    alpha_c = float(np.nanmedian(np.concatenate([a_low, a_up]))) if alpha is None else float(alpha)
    u_low = np.sort(-x, axis=0)[::-1][kc - 1]                 # thống kê thứ tự thứ kc của -eps
    u_up = np.sort(x, axis=0)[::-1][kc - 1]
    out = pd.DataFrame({"alpha_lower": a_low, "alpha_upper": a_up,
                        "c_lower": kc / n * np.maximum(u_low, 0.0) ** alpha_c,
                        "c_upper": kc / n * np.maximum(u_up, 0.0) ** alpha_c}, index=eps.columns)
    out.attrs["alpha"] = alpha_c
    return out


def theoretical_gamma(B: np.ndarray, c_lower: np.ndarray, c_upper: np.ndarray, alpha: float,
                      zero_tol: float = 1e-10, alpha_h: np.ndarray | None = None,
                      dominant_only: bool = False, names: list[str] | None = None) -> np.ndarray:
    r"""$\Gamma^L$ lý thuyết (single big jump) có xử lý dấu; đường chéo NaN.

    $A = (I-B)^{-1}$, $s_{hi} = \operatorname{sgn}A_{hi}$, $\kappa_{hi} = c^-_h$ nếu $A_{hi} > 0$, $c^+_h$ nếu
    $A_{hi} < 0$ (cú nhảy trái của $X_i$ đến từ đuôi trái của $\varepsilon_h$ nếu $A_{hi} > 0$, đuôi phải nếu âm):
    $w_{ih} = |A_{hi}|^\alpha\kappa_{hi}/\sum_l |A_{li}|^\alpha\kappa_{li}$ và
    $\Gamma^L_{ij} = \frac12 + \frac12\sum_h w_{ih}\,s_{hi}\operatorname{sgn}(A_{hj})$.

    ``|A| < zero_tol`` được coi là 0. ``dominant_only=True`` (cần ``alpha_h`` dạng $(p,)$ hoặc $(p, 2)$ với cột
    [trái, phải]): với mỗi $i$ chỉ giữ số hạng $h$ có chỉ số đuôi tương ứng $\le$ chỉ số nhỏ nhất của cột $i$ cộng
    ``DOMINANCE_MARGIN`` (đuôi nặng nhất áp đảo); khi đó ``alpha`` chỉ dùng cho các số hạng được giữ. Quy tắc này là
    hiệu chỉnh mẫu hữu hạn (heuristic), không phải kết quả tiệm cận (xem ``DOMINANCE_MARGIN``).

    Đầu vào không hợp lệ gây ``ValueError``: ``alpha`` không hữu hạn hoặc $\le 0$, hằng số đuôi NaN/vô hạn/âm,
    ``alpha_h`` có NaN, hoặc cột $i$ có tổng trọng số bằng 0 (vd ``c_lower`` toàn 0) — thông báo nêu chỉ số
    (và tên nếu truyền ``names``) của cột đó thay vì trả NaN im lặng."""
    B = np.asarray(B, dtype=float)
    p = B.shape[0]
    if B.ndim != 2 or B.shape[1] != p:
        raise ValueError("B phải là ma trận vuông")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha phải hữu hạn và dương")
    c_lower = np.asarray(c_lower, dtype=float)
    c_upper = np.asarray(c_upper, dtype=float)
    if c_lower.shape != (p,) or c_upper.shape != (p,):
        raise ValueError("c_lower, c_upper phải có độ dài p")
    for label, c in (("c_lower", c_lower), ("c_upper", c_upper)):
        if not np.isfinite(c).all() or (c < 0).any():
            raise ValueError(f"{label} phải hữu hạn và không âm (hằng số đuôi), nhận {c}")
    A = total_effects(B)
    A[np.abs(A) < zero_tol] = 0.0
    sgn = np.sign(A)                                                  # [h, i]
    kappa = np.where(A > 0, c_lower[:, None], c_upper[:, None])
    W = np.abs(A) ** alpha * kappa
    if dominant_only:
        if alpha_h is None:
            raise ValueError("dominant_only=True cần alpha_h")
        al = np.asarray(alpha_h, dtype=float)
        al = np.column_stack([al, al]) if al.ndim == 1 else al
        if al.shape != (p, 2):
            raise ValueError("alpha_h phải có dạng (p,) hoặc (p, 2)")
        if not np.isfinite(al).all():
            raise ValueError("alpha_h có giá trị NaN/vô hạn")
        expo = np.where(A > 0, al[:, [0]], al[:, [1]])
        expo = np.where(A == 0, np.inf, expo)
        W = W * (expo <= expo.min(axis=0, keepdims=True) + DOMINANCE_MARGIN)
    col = W.sum(axis=0)
    if (col <= 0).any():
        bad = [int(i) for i in np.nonzero(col <= 0)[0]]
        label = ", ".join(f"cột {i}" + (f" ({names[i]})" if names is not None else "") for i in bad)
        raise ValueError(f"Tổng trọng số bằng 0 tại {label}: mọi hằng số đuôi tương ứng bằng 0 (hoặc bị dominance loại)")
    w = W / col                                                       # [h, i]
    gamma = 0.5 + 0.5 * (w * sgn).T @ sgn
    np.fill_diagonal(gamma, np.nan)
    return gamma


# ---------------------------------------------------------------------------
# beta^X
# ---------------------------------------------------------------------------

def scale_ratios(sigma: pd.DataFrame | np.ndarray) -> np.ndarray:
    r"""Mảng $n \times p \times p$ với $r_{t,i,j} = \sigma_{jt}/\sigma_{it}$."""
    s = np.asarray(sigma, dtype=float)
    return s[:, None, :] / s[:, :, None]


def beta_x_path(B_z: pd.DataFrame, sigma: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    r"""$\beta^X_{ij,t} = \beta^Z_{ij}\,\sigma_{jt}/\sigma_{it}$ cho các cặp (i, j); cột tên ``"i->j"``."""
    out = {f"{i}->{j}": B_z.loc[i, j] * sigma[j] / sigma[i] for i, j in pairs}
    return pd.DataFrame(out, index=sigma.index)


def beta_x_aggregate(B_z: pd.DataFrame, sigma: pd.DataFrame, how: str = "median",
                     z: pd.DataFrame | None = None) -> pd.DataFrame:
    r"""$\bar\beta^X_{ij} = \beta^Z_{ij}\,\bar r_{ij}$, $\bar r_{ij}$ tổng hợp của $\sigma_{jt}/\sigma_{it}$:
    ``"median"`` (mặc định), ``"mean"``, ``"geomean"`` $= \exp(\overline{\log r})$ (nhất quán $r_{ij} = 1/r_{ji}$),
    ``"ls"`` $= \sum_t \sigma_{jt}\sigma_{it}Z_{it}^2 / \sum_t \sigma_{it}^2 Z_{it}^2$ (hệ số chiếu bình phương nhỏ
    nhất, xấp xỉ giới hạn của OLS trên $X$; cần ``z``)."""
    if how not in ("median", "mean", "geomean", "ls"):
        raise ValueError("how phải thuộc {'median', 'mean', 'geomean', 'ls'}")
    cols = list(B_z.columns)
    s = sigma[cols].to_numpy(dtype=float)
    if how == "ls":
        if z is None:
            raise ValueError("how='ls' cần z")
        zz = z[cols].to_numpy(dtype=float) ** 2
        num = np.einsum("tj,ti->ij", s, s * zz)
        den = ((s ** 2) * zz).sum(axis=0)[:, None]
        rbar = num / den
    else:
        r = scale_ratios(s)
        rbar = {"median": lambda: np.median(r, axis=0), "mean": lambda: r.mean(axis=0),
                "geomean": lambda: np.exp(np.log(r).mean(axis=0))}[how]()
    return pd.DataFrame(B_z.to_numpy(dtype=float) * rbar, index=B_z.index, columns=B_z.columns)


# ---------------------------------------------------------------------------
# Gamma^X theo mô hình
# ---------------------------------------------------------------------------

def simulate_x_from_sem(B: np.ndarray, eps: np.ndarray, sigma: np.ndarray, mu: np.ndarray,
                        rng: np.random.Generator, resample: str = "permute",
                        limits: tuple[float, float] | None = None,
                        intercept: np.ndarray | None = None) -> np.ndarray:
    r"""$\hat X_t = \mu + \sigma_t \odot \big((c + \varepsilon^*_t)(I-B)^{-1}\big)$, tuỳ chọn cắt tại ``limits``.

    ``resample``: ``"none"`` dùng nguyên $\hat\varepsilon$ (khi đó $\hat X \equiv X$ — đồng nhất thức, chỉ để kiểm),
    ``"permute"`` hoán vị độc lập từng cột (giữ phân phối biên, phá phụ thuộc), ``"bootstrap"`` lấy mẫu có hoàn lại
    độc lập từng cột. ``intercept`` $c$ mặc định 0."""
    eps = np.asarray(eps, dtype=float)
    n, p = eps.shape
    if resample == "none":
        e = eps
    elif resample == "permute":
        e = np.column_stack([rng.permutation(eps[:, j]) for j in range(p)])
    elif resample == "bootstrap":
        e = np.column_stack([eps[rng.integers(0, n, n), j] for j in range(p)])
    else:
        raise ValueError("resample phải thuộc {'none', 'permute', 'bootstrap'}")
    c = np.zeros(p) if intercept is None else np.asarray(intercept, dtype=float)
    z = (e + c) @ total_effects(B)
    x = np.asarray(mu, dtype=float) + np.asarray(sigma, dtype=float) * z
    return x if limits is None else np.clip(x, limits[0], limits[1])


def model_implied_gamma(B: np.ndarray, eps: np.ndarray, sigma: np.ndarray, mu: np.ndarray, k: int, seed: int,
                        n_rep: int = 20, limits: tuple[float, float] | None = None,
                        intercept: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""$\Gamma^{X,\text{model}} = \frac1R\sum_r \Gamma^L(\hat X^{(r)})$ trên $R$ lần hoán vị nhiễu; trả (trung bình,
    độ lệch chuẩn) theo ô. Hạt giống đi qua ``SeedSequence`` nên tái lập được."""
    mats = np.stack([causal_tail_matrix(simulate_x_from_sem(B, eps, sigma, mu, np.random.default_rng(ss), "permute",
                                                            limits, intercept), k=k)
                     for ss in spawn_seeds(seed, n_rep)])
    with warnings.catch_warnings():                       # đường chéo luôn NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(mats, axis=0), np.nanstd(mats, axis=0, ddof=1 if n_rep > 1 else 0)


def recovered_orders(gammas: dict[str, np.ndarray], names: list[str]) -> pd.DataFrame:
    """Thứ tự EASE suy ra từ mỗi ma trận $\\Gamma$: hàng = bước (1..p), cột = tên ma trận, giá trị = tên biến."""
    cols = {}
    for key, g in gammas.items():
        g = np.asarray(g, dtype=float)
        if g.shape != (len(names), len(names)):
            raise ValueError(f"Ma trận {key!r} có kích thước {g.shape}, cần {(len(names),) * 2}")
        cols[key] = np.asarray(names, dtype=object)[ease_order_from_matrix(g)[0]]
    return pd.DataFrame(cols, index=np.arange(1, len(names) + 1))
