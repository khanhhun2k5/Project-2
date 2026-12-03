r"""Bộ phát hiện phần đuôi KHÔNG biến thiên chính quy.

Giả thuyết cần kiểm tra cho một đuôi (mất mát hoặc lợi nhuận) của mã cổ phiếu:

.. math::  P(X > x) \sim c\,\ell(x)\,x^{-\alpha},\quad \alpha>0,\ \ell \in RV_0 .

Tương đương (định lý Gnedenko): :math:`\bar F \in RV_{-\alpha}` $\Leftrightarrow$ F thuộc miền hút Fréchet
với chỉ số cực trị :math:`\gamma = 1/\alpha > 0`. Do đó một đuôi KHÔNG biến thiên chính quy khi:

* **BOUNDED** — điểm cuối hữu hạn, :math:`\gamma<0` có ý nghĩa (ví dụ biên độ giá $\pm 7\%$),
* **LIGHT** — đuôi nhẹ hơn lũy thừa (miền Gumbel: mũ, chuẩn) hoặc cắt cụt "mềm":
  đỉnh mẫu quá thấp so với Pareto, hoặc Vuong nghiêng về mũ/lognormal,
* **POOR_FIT** — có vẻ nặng nhưng dạng lũy thừa bị bác bỏ ở đuôi (KS bootstrap).

Kết luận **RV** nghĩa là "không bác bỏ được RV và $\gamma$ > 0 có ý nghĩa" — tương thích, không
phải chứng minh. Giới hạn đã biết: lognormal $\sigma$ lớn gần như không phân biệt được với Pareto
ở cỡ mẫu vài nghìn quan sát.

Quy trình (với mẫu dương ``x`` là độ lớn của đuôi):

1. Chọn số thống kê thứ tự ``k`` (ngưỡng ``u = X_(k+1)``) cực tiểu khoảng cách KS giữa
   đuôi thực nghiệm và Pareto ước lượng Hill (Clauset, Shalizi & Newman 2009).
2. Ước lượng Hill :math:`\hat\alpha = 1/\hat\gamma_H` và ước lượng moment
   (Dekkers, Einmahl & de Haan 1989) :math:`\hat\gamma_M` kèm khoảng tin cậy tiệm cận.
3. Kiểm định cắt cụt: dưới Pareto, ``max/u`` của k điểm đuôi thoả
   :math:`P(\max/u \le y) = (1-y^{-\alpha})^k`; p-value nhỏ $\Rightarrow$ đỉnh "quá thấp" $\Rightarrow$ bị chặn.
4. Kiểm định Vuong (tỷ số hợp lý chuẩn hoá) Pareto vs mũ dịch chuyển và vs lognormal cắt trái.
5. Bootstrap bán tham số cho p-value độ khớp KS (chọn lại ``k`` trong mỗi lần lặp).
6. Chẩn đoán phụ: độ ổn định đường Hill và độ dốc log–log của
   :math:`\hat\ell(x) = x^{\hat\alpha}\bar F_n(x)` ($\approx$ 0 nếu :math:`\ell` biến thiên chậm).

Lưu ý: các p-value giả định quan sát độc lập; lợi suất có cụm biến động nên p-value chỉ mang
tính tham khảo (dự án phân tích trực tiếp lợi suất gốc, không lọc phần dư).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from ..core.parallel import pmap

# Tăng khi thuật toán của bộ phát hiện đổi kết quả (là một phần khoá đệm)
ALGO_VERSION = "1"


class Verdict(str, Enum):
    """Kết luận của bộ phát hiện cho một đuôi."""

    RV = "RV"                        # biến thiên chính quy (miền Fréchet)
    BOUNDED = "NOT_RV_BOUNDED"       # điểm cuối hữu hạn / cắt cụt
    LIGHT = "NOT_RV_LIGHT"           # đuôi nhẹ (miền Gumbel)
    POOR_FIT = "NOT_RV_POOR_FIT"     # dạng lũy thừa bị bác bỏ
    INCONCLUSIVE = "INCONCLUSIVE"    # chưa đủ bằng chứng theo hướng nào
    INSUFFICIENT = "INSUFFICIENT_DATA"

    @property
    def is_regularly_varying(self) -> bool:
        return self is Verdict.RV

    @property
    def is_not_regularly_varying(self) -> bool:
        return self in (Verdict.BOUNDED, Verdict.LIGHT, Verdict.POOR_FIT)


VERDICT_LABEL_VI: dict[Verdict, str] = {
    Verdict.RV: "Tương thích biến thiên chính quy",
    Verdict.BOUNDED: r"Không RV — bị chặn ($\gamma$ < 0)",
    Verdict.LIGHT: "Không RV — nhẹ hơn lũy thừa",
    Verdict.POOR_FIT: "Không RV — không khớp lũy thừa",
    Verdict.INCONCLUSIVE: "Chưa kết luận",
    Verdict.INSUFFICIENT: "Thiếu dữ liệu",
}


@dataclass(frozen=True)
class DetectorConfig:
    r"""Tham số của bộ phát hiện.

    Attributes:
        min_n: số quan sát dương tối thiểu của đuôi.
        k_min: số điểm đuôi nhỏ nhất được xét khi chọn ngưỡng.
        k_max_frac: tỷ lệ tối đa của mẫu được coi là đuôi.
        n_grid: số điểm lưới (thang log) cho ``k``.
        level: mức ý nghĩa cho các kiểm định.
        gof_threshold: p-value KS bootstrap dưới ngưỡng này $\Rightarrow$ bác bỏ dạng lũy thừa.
        n_boot: số lần bootstrap (0 = bỏ qua kiểm định độ khớp).
        seed: hạt giống ngẫu nhiên (bootstrap tái lập được).
    """

    min_n: int = 200
    k_min: int = 30
    k_max_frac: float = 0.15
    n_grid: int = 40
    level: float = 0.05
    gof_threshold: float = 0.10
    n_boot: int = 100
    seed: int | None = 12345

    def __post_init__(self) -> None:
        if self.k_min < 5:
            raise ValueError(r"k_min phải >= 5")
        if not 0 < self.k_max_frac < 1:
            raise ValueError("k_max_frac phải thuộc (0, 1)")
        if not 0 < self.level < 1 or not 0 < self.gof_threshold < 1:
            raise ValueError("level và gof_threshold phải thuộc (0, 1)")
        if self.n_boot < 0 or self.n_grid < 2:
            raise ValueError(r"n_boot >= 0 và n_grid >= 2")


@dataclass(frozen=True)
class TailDiagnosis:
    """Kết quả chẩn đoán một đuôi."""

    verdict: Verdict
    n: int
    k: int = 0
    threshold: float = np.nan
    alpha_hill: float = np.nan
    alpha_se: float = np.nan
    gamma_moment: float = np.nan
    gamma_ci_low: float = np.nan
    gamma_ci_high: float = np.nan
    ks_distance: float = np.nan
    gof_pvalue: float = np.nan
    truncation_pvalue: float = np.nan
    vuong_exp_z: float = np.nan
    vuong_exp_p: float = np.nan
    vuong_lognorm_z: float = np.nan
    vuong_lognorm_p: float = np.nan
    hill_cv: float = np.nan
    ell_slope: float = np.nan
    max_value: float = np.nan
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def label_vi(self) -> str:
        return VERDICT_LABEL_VI[self.verdict]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        d["verdict_vi"] = self.label_vi
        d["reasons"] = "; ".join(self.reasons)
        return d


# ---------------------------------------------------------------------------
# Ước lượng cơ bản
# ---------------------------------------------------------------------------

def _positive_desc(x: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    """Giữ các giá trị hữu hạn > 0, sắp xếp giảm dần."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return np.sort(arr)[::-1]


def _check_k(n: int, k: int) -> None:
    if not 1 <= k <= n - 1:
        raise ValueError(f"k phải thuộc [1, n-1] = [1, {n - 1}], nhận {k}")


def hill_path(x: np.ndarray | pd.Series, k_max: int | None = None) -> np.ndarray:
    r"""Ước lượng Hill :math:`\hat\gamma_H(k)` cho k = 1..k_max (vector hoá)."""
    xs = _positive_desc(x)
    n = xs.size
    if n < 2:
        return np.array([])
    k_max = n - 1 if k_max is None else min(int(k_max), n - 1)
    logs = np.log(xs)
    k = np.arange(1, k_max + 1)
    return np.cumsum(logs[:k_max]) / k - logs[1:k_max + 1]


def hill_estimator(x: np.ndarray | pd.Series, k: int) -> float:
    r"""Ước lượng Hill của chỉ số cực trị :math:`\gamma = 1/\alpha` dùng k thống kê thứ tự lớn nhất."""
    xs = _positive_desc(x)
    _check_k(xs.size, k)
    logs = np.log(xs)
    return float(logs[:k].mean() - logs[k])


def moment_estimator(x: np.ndarray | pd.Series, k: int) -> float:
    r"""Ước lượng moment Dekkers–Einmahl–de Haan, hợp lệ với mọi :math:`\gamma \in \mathbb R`."""
    xs = _positive_desc(x)
    _check_k(xs.size, k)
    excess = np.log(xs[:k]) - np.log(xs[k])
    m1 = excess.mean()
    m2 = (excess ** 2).mean()
    if m2 <= 0:
        return float("nan")
    return float(m1 + 1.0 - 0.5 / (1.0 - m1 ** 2 / m2))


def moment_asymptotic_variance(gamma: float) -> float:
    r"""Phương sai tiệm cận của $\sqrt k(\hat{\gamma}_M$ - $\gamma$) (Dekkers, Einmahl & de Haan 1989)."""
    if not np.isfinite(gamma):
        return float("nan")
    if gamma >= 0:
        return 1.0 + gamma ** 2
    g = gamma
    return float((1 - g) ** 2 * (1 - 2 * g) * (1 - g + 6 * g ** 2) / ((1 - 3 * g) * (1 - 4 * g)))


def ks_pareto_distance(xs_desc: np.ndarray, k: int, alpha: float) -> float:
    """Khoảng cách KS giữa k điểm vượt ngưỡng u = X_(k+1) và Pareto(u, alpha)."""
    u = xs_desc[k]
    y = xs_desc[:k][::-1]                      # tăng dần
    f_model = 1.0 - (y / u) ** (-alpha)
    i = np.arange(1, k + 1)
    return float(max(np.max(i / k - f_model), np.max(f_model - (i - 1) / k)))


def _k_grid(n: int, cfg: DetectorConfig) -> np.ndarray:
    k_max = min(int(cfg.k_max_frac * n), n - 1)
    if k_max < cfg.k_min:
        return np.array([], dtype=int)
    grid = np.unique(np.geomspace(cfg.k_min, k_max, cfg.n_grid).astype(int))
    return grid[(grid >= cfg.k_min) & (grid <= k_max)]


def select_threshold(xs_desc: np.ndarray, k_grid: np.ndarray) -> tuple[int, float, float]:
    r"""Chọn k cực tiểu KS. Trả về (k, alpha_hill, D).

    Tính D cho cả lưới bằng một ma trận (|lưới| $\times$ k_max), phần tử vượt k bị che bằng $-\infty$; phép tính
    từng phần tử giống ``ks_pareto_distance`` nên kết quả giống hệt vòng lặp từng k.
    """
    if k_grid.size == 0:
        raise ValueError("Lưới k rỗng")
    gam = hill_path(xs_desc, int(k_grid.max()))
    default = (int(k_grid[0]), np.nan, np.inf)
    ks = np.asarray(k_grid, dtype=int)
    g = gam[ks - 1]
    ok = np.isfinite(g) & (g > 0)
    if not ok.any():
        return default
    ks, alpha = ks[ok], 1.0 / g[ok]
    i = np.arange(1, ks.max() + 1)[None, :]
    k_col = ks[:, None]
    valid = i <= k_col
    y = xs_desc[np.where(valid, k_col - i, 0)]            # y_i = xs[k − i]: tăng dần theo i
    f_model = 1.0 - (y / xs_desc[ks][:, None]) ** (-alpha[:, None])
    d_up = np.where(valid, i / k_col - f_model, -np.inf).max(axis=1)
    d_lo = np.where(valid, f_model - (i - 1) / k_col, -np.inf).max(axis=1)
    d = np.where(d_lo > d_up, d_lo, d_up)                 # như max(a, b) của Python
    d = np.where(np.isnan(d), np.inf, d)
    j = int(np.argmin(d))
    if not d[j] < np.inf:
        return default
    return int(ks[j]), float(alpha[j]), float(d[j])


# ---------------------------------------------------------------------------
# Kiểm định
# ---------------------------------------------------------------------------

def truncation_pvalue(xs_desc: np.ndarray, k: int, alpha: float) -> float:
    r"""p-value một phía cho "đỉnh quá thấp so với Pareto" (bằng chứng cắt cụt).

    Có điều kiện theo ngưỡng u = X_(k+1), k điểm vượt ngưỡng i.i.d. Pareto(u, $\alpha$) nên
    :math:`P(X_{(1)}/u \le y) = (1 - y^{-\alpha})^k`. Dùng $\alpha$ ước lượng (xấp xỉ plug-in).
    """
    ratio = xs_desc[0] / xs_desc[k]
    if ratio <= 1:
        return 0.0
    tail_prob = ratio ** (-alpha)
    if tail_prob >= 1:
        return 0.0
    return float(np.exp(k * np.log1p(-tail_prob)))


def _loglik_pareto(y: np.ndarray, u: float, alpha: float) -> np.ndarray:
    return np.log(alpha) + alpha * np.log(u) - (alpha + 1.0) * np.log(y)


def _loglik_exponential(y: np.ndarray, u: float) -> np.ndarray:
    mean_excess = np.mean(y - u)
    if mean_excess <= 0:
        return np.full_like(y, np.nan)
    lam = 1.0 / mean_excess
    return np.log(lam) - lam * (y - u)


def _loglik_truncated_lognormal(y: np.ndarray, u: float) -> np.ndarray:
    """Log-likelihood từng điểm của lognormal cắt trái tại u (tham số MLE số)."""
    ly = np.log(y)
    lu = np.log(u)

    def nll(theta: np.ndarray) -> float:
        mu, log_s = theta
        s = np.exp(log_s)
        z_u = (lu - mu) / s
        ll = stats.norm.logpdf(ly, mu, s) - ly - special.log_ndtr(-z_u)
        val = -np.sum(ll)
        return float(val) if np.isfinite(val) else 1e300

    s0 = max(np.std(ly), 1e-3)
    best = None
    for mu0 in (np.mean(ly), lu, lu - 3 * s0):
        res = optimize.minimize(nll, x0=np.array([mu0, np.log(s0)]), method="L-BFGS-B",
                                bounds=[(lu - 60.0, lu + 60.0), (np.log(1e-4), np.log(50.0))])
        if best is None or res.fun < best.fun:
            best = res
    mu, log_s = best.x
    s = np.exp(log_s)
    return stats.norm.logpdf(ly, mu, s) - ly - special.log_ndtr(-(lu - mu) / s)


def vuong_test(ll_a: np.ndarray, ll_b: np.ndarray) -> tuple[float, float]:
    """Kiểm định Vuong cho mô hình không lồng nhau. z > 0 nghiêng về A. Trả (z, p hai phía)."""
    d = np.asarray(ll_a, float) - np.asarray(ll_b, float)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return float("nan"), float("nan")
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0, 1.0
    z = d.sum() / (np.sqrt(d.size) * sd)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def _hill_cv(xs_desc: np.ndarray, k: int, k_max: int) -> float:
    lo, hi = max(5, k // 2), min(2 * k, k_max)
    if hi <= lo:
        return float("nan")
    gam = hill_path(xs_desc, hi)[lo - 1:hi]
    gam = gam[gam > 0]
    if gam.size < 2:
        return float("nan")
    alpha = 1.0 / gam
    return float(alpha.std() / alpha.mean())


def _ell_slope(xs_desc: np.ndarray, k: int, alpha: float) -> float:
    r"""Độ dốc log–log của :math:`\hat\ell(x) = x^{\hat\alpha}\bar F_n(x)` trên k điểm đuôi."""
    n = xs_desc.size
    x = xs_desc[:k]
    surv = np.arange(1, k + 1) / n
    log_ell = alpha * np.log(x) + np.log(surv)
    lx = np.log(x)
    if np.ptp(lx) == 0:
        return float("nan")
    return float(np.polyfit(lx, log_ell, 1)[0])


def scaling_exponent_path(x: np.ndarray | pd.Series, t: float = 2.0,
                          k_values: np.ndarray | None = None) -> pd.DataFrame:
    r"""Số mũ tỷ lệ :math:`\alpha_t(u) = -\log(\bar F_n(tu)/\bar F_n(u))/\log t`.

    Với :math:`\bar F\in RV_{-\alpha}` thì :math:`\alpha_t(u)\to\alpha` khi u lớn, với mọi t.
    """
    xs = _positive_desc(x)
    n = xs.size
    if k_values is None:
        k_values = np.unique(np.geomspace(10, max(11, n // 5), 40).astype(int))
    asc = xs[::-1]
    rows = []
    for k in k_values:
        if k >= n:
            continue
        u = xs[k]
        s_u = (n - np.searchsorted(asc, u, side="right")) / n
        s_tu = (n - np.searchsorted(asc, t * u, side="right")) / n
        if s_u > 0 and s_tu > 0:
            rows.append({"k": int(k), "u": u, "alpha_t": -np.log(s_tu / s_u) / np.log(t)})
    return pd.DataFrame(rows, columns=["k", "u", "alpha_t"])


# ---------------------------------------------------------------------------
# Bộ phát hiện
# ---------------------------------------------------------------------------

class RegularVariationDetector:
    """Phát hiện đuôi không biến thiên chính quy cho một mẫu dương.

    Ví dụ::

        det = RegularVariationDetector()
        diag = det.diagnose_returns(returns, tail="left")
        diag.verdict, diag.alpha_hill
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()

    # -- API công khai -------------------------------------------------
    def diagnose(self, x: np.ndarray | pd.Series | list[float]) -> TailDiagnosis:
        """Chẩn đoán đuôi phải của mẫu ``x`` (chỉ dùng các giá trị > 0)."""
        cfg = self.config
        xs = _positive_desc(x)
        n = xs.size
        grid = _k_grid(n, cfg)
        if n < cfg.min_n or grid.size == 0:
            return TailDiagnosis(Verdict.INSUFFICIENT, n=n,
                                 reasons=(f"n = {n} < {cfg.min_n} hoặc không đủ điểm đuôi",))
        k, alpha, d_obs = select_threshold(xs, grid)
        if not np.isfinite(alpha):
            return TailDiagnosis(Verdict.INSUFFICIENT, n=n,
                                 reasons=("Không ước lượng được Hill (giá trị trùng nhau)",))
        u = xs[k]
        y = xs[:k]
        gamma_m = moment_estimator(xs, k)
        half = stats.norm.ppf(1 - cfg.level / 2) * np.sqrt(moment_asymptotic_variance(gamma_m) / k)
        g_lo, g_hi = gamma_m - half, gamma_m + half
        p_trunc = truncation_pvalue(xs, k, alpha)
        ll_p = _loglik_pareto(y, u, alpha)
        z_exp, p_exp = vuong_test(ll_p, _loglik_exponential(y, u))
        z_ln, p_ln = vuong_test(ll_p, _loglik_truncated_lognormal(y, u))
        verdict, reasons = self._decide(g_lo, g_hi, p_trunc, z_exp, p_exp, z_ln, p_ln, float("nan"))
        p_gof = float("nan")
        # Bootstrap (tốn thời gian) chỉ cần khi các kiểm định rẻ chưa bác bỏ RV
        if cfg.n_boot > 0 and verdict in (Verdict.RV, Verdict.INCONCLUSIVE):
            p_gof = self._bootstrap_gof(xs, k, alpha, d_obs, grid)
            verdict, reasons = self._decide(g_lo, g_hi, p_trunc, z_exp, p_exp, z_ln, p_ln, p_gof)
        return TailDiagnosis(
            verdict=verdict, n=n, k=k, threshold=float(u), alpha_hill=float(alpha),
            alpha_se=float(alpha / np.sqrt(k)), gamma_moment=gamma_m,
            gamma_ci_low=float(g_lo), gamma_ci_high=float(g_hi), ks_distance=float(d_obs),
            gof_pvalue=p_gof, truncation_pvalue=p_trunc, vuong_exp_z=z_exp, vuong_exp_p=p_exp,
            vuong_lognorm_z=z_ln, vuong_lognorm_p=p_ln,
            hill_cv=_hill_cv(xs, k, int(grid.max())), ell_slope=_ell_slope(xs, k, alpha),
            max_value=float(xs[0]), reasons=tuple(reasons),
        )

    def diagnose_returns(self, returns: np.ndarray | pd.Series, tail: str = "left") -> TailDiagnosis:
        """Chẩn đoán đuôi trái (mất mát, ``tail='left'``) hoặc phải của chuỗi lợi suất."""
        return self.diagnose(tail_sample(returns, tail))

    # -- Nội bộ --------------------------------------------------------
    def _decide(self, g_lo: float, g_hi: float, p_trunc: float, z_exp: float, p_exp: float,
                z_ln: float, p_ln: float, p_gof: float) -> tuple[Verdict, list[str]]:
        lvl = self.config.level
        reasons: list[str] = []
        if g_hi < 0:
            reasons.append(rf"$\hat{{\gamma}}_M$ < 0 có ý nghĩa (CI trên = {g_hi:.3f}): điểm cuối hữu hạn")
            if p_trunc < lvl:
                reasons.append(f"Đỉnh mẫu quá thấp so với Pareto (p cắt cụt = {p_trunc:.2g})")
            return Verdict.BOUNDED, reasons
        # Đỉnh quá thấp nhưng γ không âm rõ rệt: đuôi nhẹ hơn lũy thừa hoặc cắt cụt "mềm"
        if p_trunc < lvl:
            reasons.append(f"Đỉnh mẫu quá thấp so với Pareto (p cắt cụt = {p_trunc:.2g})")
        if z_exp < 0 and p_exp < lvl:
            reasons.append(f"Vuong nghiêng về hàm mũ (z = {z_exp:.2f}, p = {p_exp:.2g})")
        if z_ln < 0 and p_ln < lvl:
            reasons.append(f"Vuong nghiêng về lognormal (z = {z_ln:.2f}, p = {p_ln:.2g})")
        if reasons:
            return Verdict.LIGHT, reasons
        if np.isfinite(p_gof) and p_gof < self.config.gof_threshold:
            return Verdict.POOR_FIT, [f"KS bootstrap bác bỏ Pareto ở đuôi (p = {p_gof:.2f})"]
        if g_lo > 0:
            return Verdict.RV, [rf"$\hat{{\gamma}}_M$ > 0 có ý nghĩa (CI dưới = {g_lo:.3f}); Pareto không bị bác bỏ"]
        return Verdict.INCONCLUSIVE, [rf"CI của $\hat{{\gamma}}_M$ chứa 0 ([{g_lo:.3f}, {g_hi:.3f}])"]

    def _bootstrap_gof(self, xs: np.ndarray, k: int, alpha: float, d_obs: float,
                       grid: np.ndarray) -> float:
        """p-value KS bằng bootstrap bán tham số (Clauset et al. 2009)."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        n = xs.size
        u = xs[k]
        body = xs[k:]
        exceed = 0
        valid = 0
        for _ in range(cfg.n_boot):
            n_tail = rng.binomial(n, k / n)
            tail = u * rng.random(n_tail) ** (-1.0 / alpha)
            sample = np.concatenate([tail, rng.choice(body, size=n - n_tail, replace=True)])
            xs_b = np.sort(sample)[::-1]
            _, _, d_b = select_threshold(xs_b, grid)
            if not np.isfinite(d_b):  # không chọn được ngưỡng (giá trị trùng) -> bỏ lần lặp
                continue
            valid += 1
            exceed += d_b >= d_obs
        if valid == 0:
            return float("nan")
        return float((exceed + 1) / (valid + 1))


# ---------------------------------------------------------------------------
# Tiện ích cho chuỗi lợi suất
# ---------------------------------------------------------------------------

def tail_sample(returns: np.ndarray | pd.Series, tail: str = "left") -> np.ndarray:
    r"""Độ lớn của đuôi: ``left`` $\to$ -r với r < 0 (mất mát), ``right`` $\to$ r với r > 0."""
    r = np.asarray(returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    if tail == "left":
        return -r[r < 0]
    if tail == "right":
        return r[r > 0]
    raise ValueError("tail phải là 'left' hoặc 'right'")


def _diagnose_one(detector: RegularVariationDetector, values: np.ndarray, tail: str) -> TailDiagnosis:
    return detector.diagnose_returns(values, tail)


def diagnose_panel(returns: pd.DataFrame, detector: RegularVariationDetector | None = None,
                   tails: tuple[str, ...] = ("left", "right"), min_obs: int = 750,
                   label: str = "", n_jobs: int | None = None) -> pd.DataFrame:
    """Chạy bộ phát hiện cho mọi cột (mã) của ma trận lợi suất; mỗi (mã, đuôi) là một tác vụ song song."""
    detector = detector or RegularVariationDetector()
    cells, tasks, diags = [], [], {}
    for sym in returns.columns:
        series = returns[sym].dropna()
        for tail in tails:
            cells.append((sym, tail))
            if series.size < min_obs:
                diags[(sym, tail)] = TailDiagnosis(Verdict.INSUFFICIENT, n=int(series.size),
                                                   reasons=(f"Chuỗi có {series.size} < {min_obs} quan sát",))
            else:
                tasks.append((detector, series.to_numpy(), tail))
    keys = [c for c in cells if c not in diags]
    diags.update(zip(keys, pmap(_diagnose_one, tasks, n_jobs)))
    return pd.DataFrame([{"symbol": sym, "tail": tail, "series": label, **diags[(sym, tail)].to_dict()}
                         for sym, tail in cells])
