r"""GARCH(1,1)-t có kiểm duyệt (Tobit-GARCH) cho lợi suất bị chặn bởi biên độ giá.

Mô hình: $r_t = \mu + \varepsilon_t$, $\varepsilon_t = \sigma_t z_t$, $z_t$ là Student-t chuẩn hoá
(phương sai 1, $\nu > 2$ bậc tự do) và

$$\sigma_t^2 = \omega + a\,\tilde\varepsilon_{t-1}^2 + b\,\sigma_{t-1}^2 .$$

Lợi suất quan sát bị chặn trong $[c_{lo}, c_{hi}]$: quan sát chạm biên chỉ cho biết lợi suất
tiềm ẩn $r_t^* \ge c_{hi}$ (hoặc $\le c_{lo}$). Hợp lý:

* quan sát thường: $\log f_z\big((r_t-\mu)/\sigma_t\big) - \log\sigma_t$;
* chạm trần: $\log P\big(z_t \ge (c_{hi}-\mu)/\sigma_t\big)$; chạm sàn: $\log P\big(z_t \le (c_{lo}-\mu)/\sigma_t\big)$.

Trong đệ quy phương sai, với quan sát kiểm duyệt $\tilde\varepsilon_{t-1}^2 = \sigma_{t-1}^2\,E[z^2 \mid z \text{ vượt ngưỡng}]$
(``variance_update="conditional"``). Vì ngưỡng chuẩn hoá phụ thuộc chính $\sigma_{t-1}$, đệ quy được giải
bằng lặp điểm bất động vài vòng trên bộ lọc tuyến tính (``scipy.signal.lfilter``), nhanh và đủ chính xác.
``variance_update="observed"`` dùng giá trị đã bị chặn (để so sánh). Không truyền ngưỡng (``None``)
thì đây là GARCH(1,1)-t thường.

Phần dư chuẩn hoá của quan sát kiểm duyệt được thay bằng kỳ vọng có điều kiện
$E[z \mid z \ge a_t]$ (hoặc $E[z \mid z \le a_t]$), công thức đóng của phân phối t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, signal, special, stats

from ..core.parallel import pmap

NU_BOUNDS = (2.05, 60.0)
GED_NU_BOUNDS = (0.6, 5.0)
DISTS: tuple[str, ...] = ("normal", "t", "ged")
_TINY_Q = 1e-280        # dưới ngưỡng này gammaincc coi như tràn dưới -> dùng khai triển hazard


def price_limit_bounds(near: float) -> tuple[float, float]:
    r"""Ngưỡng log-return chạm sàn / trần: $(\ln(1-\text{near}),\ \ln(1+\text{near}))$."""
    return float(np.log1p(-near)), float(np.log1p(near))


def _check_side(side: str) -> None:
    if side not in ("upper", "lower"):
        raise ValueError("side phải là 'upper' hoặc 'lower'")


def _check_dist(dist: str) -> None:
    if dist not in DISTS:
        raise ValueError(f"dist phải thuộc {DISTS}, nhận được {dist!r}")


def truncated_normal_moments(a: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    r"""$E[z \mid \cdot]$, $E[z^2 \mid \cdot]$ của chuẩn $N(0,1)$: $E[z \mid z \ge a] = \phi(a)/\bar\Phi(a)$,
    $E[z^2 \mid z \ge a] = 1 + a\phi(a)/\bar\Phi(a)$ (tính qua log để ổn định với $a$ lớn).
    ``"lower"`` theo đối xứng."""
    _check_side(side)
    a = np.asarray(a, dtype=float)
    au = a if side == "upper" else -a
    m1 = np.exp(stats.norm.logpdf(au) - special.log_ndtr(-au))
    m2 = 1.0 + au * m1
    return (m1 if side == "upper" else -m1), m2


def _ged_lambda(nu: float) -> float:
    r"""$\lambda = \sqrt{2^{-2/\nu}\Gamma(1/\nu)/\Gamma(3/\nu)}$ (GED chuẩn hoá phương sai 1)."""
    return float(np.exp(0.5 * (-2.0 / nu * np.log(2.0) + special.gammaln(1 / nu) - special.gammaln(3 / nu))))


def _ged_upper_parts(au: np.ndarray, nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""($\log S(a)$, $E[z \mid z \ge a]$, $E[z^2 \mid z \ge a]$) của GED chuẩn hoá, phía trên."""
    lam = _ged_lambda(nu)
    s = 1.0 / nu
    x = np.abs(au)
    w = 0.5 * (x / lam) ** nu
    q1, q2, q3 = (special.gammaincc(k * s, w) for k in (1.0, 2.0, 3.0))   # Q(1/nu), Q(2/nu), Q(3/nu)
    c1 = 0.5 * lam * 2 ** s * np.exp(special.gammaln(2 * s) - special.gammaln(s))
    c2 = 0.5 * lam ** 2 * 2 ** (2 * s) * np.exp(special.gammaln(3 * s) - special.gammaln(s))
    t1, t2 = c1 * q2, c2 * q3                                   # T_1(|a|), T_2(|a|)
    pos = au >= 0
    tiny = pos & (q1 < _TINY_Q)
    sf = np.where(pos, 0.5 * q1, 1.0 - 0.5 * q1)
    num2 = np.where(pos, t2, 1.0 - t2)                           # M_1 = 0 nên T_1(a) = T_1(|a|) với mọi dấu của a
    with np.errstate(divide="ignore", invalid="ignore"):
        logsf = np.where(pos, np.log(0.5 * np.maximum(q1, 1e-320)), np.log(sf))
        m1, m2 = t1 / sf, num2 / sf
    if tiny.any():
        xt, wt = x[tiny], w[tiny]
        h = 0.5 * nu * xt ** (nu - 1) / lam ** nu                  # hazard của |z|
        logsf[tiny] = np.log(0.5) + (s - 1) * np.log(wt) - wt - special.gammaln(s)
        m1[tiny] = xt + 1.0 / h
        m2[tiny] = xt ** 2 + 2.0 * xt / h
    return logsf, m1, m2


def truncated_ged_moments(a: np.ndarray, nu: float, side: str) -> tuple[np.ndarray, np.ndarray]:
    r"""$E[z \mid \cdot]$, $E[z^2 \mid \cdot]$ của GED chuẩn hoá phương sai 1 (tham số hình dạng $\nu$).

    Dùng gamma không đầy đủ: $T_m(a) = \frac12\lambda^m 2^{m/\nu}\frac{\Gamma((m+1)/\nu)}{\Gamma(1/\nu)}
    Q((m+1)/\nu, w_a)$, $w_a = \frac12 (a/\lambda)^\nu$; $a < 0$ qua $T_m(a) = M_m - (-1)^m T_m(|a|)$.
    Khi $Q$ tràn dưới dùng khai triển hazard $E[z \mid z \ge a] \approx a + 1/h(a)$."""
    _check_side(side)
    a = np.asarray(a, dtype=float)
    au = a if side == "upper" else -a
    _, m1, m2 = _ged_upper_parts(au, nu)
    return (m1 if side == "upper" else -m1), m2


def truncated_moments(a: np.ndarray, dist: str, shape: float | None, side: str) -> tuple[np.ndarray, np.ndarray]:
    r"""Mômen cắt cụt $E[z \mid \cdot]$, $E[z^2 \mid \cdot]$ của phân phối chuẩn hoá ``dist`` (normal / t / ged)."""
    _check_dist(dist)
    if dist == "normal":
        return truncated_normal_moments(a, side)
    if dist == "t":
        return truncated_t_moments(a, shape, side)
    return truncated_ged_moments(a, shape, side)


def _ged_scale(nu: float) -> float:
    r"""Thang $s = \sqrt{\Gamma(1/\nu)/\Gamma(3/\nu)}$ để GED phương sai 1 $=$ ``gennorm(nu, scale=s)``."""
    return float(np.exp(0.5 * (special.gammaln(1 / nu) - special.gammaln(3 / nu))))


def std_logpdf(z: np.ndarray, dist: str, shape: float | None) -> np.ndarray:
    r"""$\log f(z)$ của phân phối chuẩn hoá phương sai 1."""
    _check_dist(dist)
    z = np.asarray(z, dtype=float)
    if dist == "normal":
        return stats.norm.logpdf(z)
    if dist == "t":
        return _log_t_std_pdf(z, shape)
    lam = _ged_lambda(shape)
    return (np.log(shape) - 0.5 * np.abs(z / lam) ** shape - np.log(lam) - (1 + 1 / shape) * np.log(2.0)
            - special.gammaln(1 / shape))


def std_logsf(a: np.ndarray, dist: str, shape: float | None) -> np.ndarray:
    r"""$\log P(z \ge a)$ (ổn định số với $a$ lớn)."""
    _check_dist(dist)
    a = np.asarray(a, dtype=float)
    if dist == "normal":
        return special.log_ndtr(-a)
    if dist == "t":
        return stats.t.logsf(a / np.sqrt((shape - 2) / shape), shape)
    return _ged_upper_parts(a, shape)[0]


def std_logcdf(a: np.ndarray, dist: str, shape: float | None) -> np.ndarray:
    r"""$\log P(z \le a) = \log P(z \ge -a)$ (đối xứng)."""
    a = np.asarray(a, dtype=float)
    if dist == "t":      # giữ đúng phép tính của bản t cũ (khớp từng bit với tham chiếu hồi quy)
        return stats.t.logcdf(a / np.sqrt((shape - 2) / shape), shape)
    return std_logsf(-a, dist, shape)


def std_cdf(z: np.ndarray, dist: str, shape: float | None) -> np.ndarray:
    r"""$F(z)$ của phân phối chuẩn hoá."""
    _check_dist(dist)
    z = np.asarray(z, dtype=float)
    if dist == "normal":
        return special.ndtr(z)
    if dist == "t":
        return stats.t.cdf(z / np.sqrt((shape - 2) / shape), shape)
    return stats.gennorm.cdf(z, shape, scale=_ged_scale(shape))


def std_ppf(u: np.ndarray, dist: str, shape: float | None) -> np.ndarray:
    r"""$F^{-1}(u)$ của phân phối chuẩn hoá (dùng cho QQ)."""
    _check_dist(dist)
    u = np.asarray(u, dtype=float)
    if dist == "normal":
        return stats.norm.ppf(u)
    if dist == "t":
        return stats.t.ppf(u, shape) * np.sqrt((shape - 2) / shape)
    return stats.gennorm.ppf(u, shape, scale=_ged_scale(shape))


def truncated_t_moments(a: np.ndarray, nu: float, side: str) -> tuple[np.ndarray, np.ndarray]:
    r"""$E[z \mid \cdot]$ và $E[z^2 \mid \cdot]$ của t chuẩn hoá $z = T\sqrt{(\nu-2)/\nu}$, $T \sim t_\nu$.

    ``side="upper"``: điều kiện $z \ge a$; ``"lower"``: $z \le a$. Với $b = a/s$, $s = \sqrt{(\nu-2)/\nu}$:
    $E[T \mid T > b] = \frac{\nu + b^2}{\nu - 1}\frac{f_\nu(b)}{1 - F_\nu(b)}$ và
    $E[T^2 \mid T > b] = \Big(b\frac{\nu+b^2}{\nu-1} f_\nu(b) + \frac{\nu}{\nu-2}\big(1 - F_{\nu-2}(b\sqrt{(\nu-2)/\nu})\big)\Big)/(1-F_\nu(b))$.
    """
    a = np.asarray(a, dtype=float)
    if side not in ("upper", "lower"):
        raise ValueError("side phải là 'upper' hoặc 'lower'")
    s = np.sqrt((nu - 2) / nu)
    b = (a if side == "upper" else -a) / s
    t = stats.t(nu)
    sf = np.maximum(t.sf(b), 1e-300)
    pdf = t.pdf(b)
    m1 = (nu + b ** 2) / (nu - 1) * pdf / sf
    m2 = (b * (nu + b ** 2) / (nu - 1) * pdf + nu / (nu - 2) * stats.t(nu - 2).sf(b * s)) / sf
    m1, m2 = m1 * s, m2 * s ** 2
    return (m1 if side == "upper" else -m1), m2


def _log_t_std_pdf(z: np.ndarray, nu: float) -> np.ndarray:
    s = np.sqrt((nu - 2) / nu)
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * nu)
    t = z / s
    return c - (nu + 1) / 2 * np.log1p(t * t / nu) - np.log(s)


def _variance_path(e: np.ndarray, omega: float, a: float, b: float, nu: float | None, lo_mask: np.ndarray,
                   hi_mask: np.ndarray, a_lo: float, a_hi: float, conditional: bool,
                   n_iter: int = 3, dist: str = "t") -> np.ndarray:
    r"""$\sigma_t^2$ với $\tilde\varepsilon^2$ của quan sát kiểm duyệt cập nhật bằng lặp điểm bất động.

    ``dist`` chọn mômen cắt cụt của phân phối chuẩn hoá (``nu`` là tham số hình dạng, bỏ qua với Normal)."""
    s0 = float(np.var(e))
    e2 = e ** 2
    sig2 = None
    for _ in range(n_iter if conditional and (lo_mask.any() or hi_mask.any()) else 1):
        if sig2 is not None:
            sd = np.sqrt(sig2)
            e2 = e ** 2
            if hi_mask.any():
                e2[hi_mask] = sig2[hi_mask] * truncated_moments(a_hi / sd[hi_mask], dist, nu, "upper")[1]
            if lo_mask.any():
                e2[lo_mask] = sig2[lo_mask] * truncated_moments(a_lo / sd[lo_mask], dist, nu, "lower")[1]
        x = omega + a * np.concatenate([[s0], e2[:-1]])
        sig2, _ = signal.lfilter([1.0], [1.0, -b], x, zi=[b * s0])
        sig2 = np.maximum(sig2, 1e-12)
    return sig2


@dataclass(frozen=True)
class CensoredGarchResult:
    """Kết quả ước lượng GARCH(1,1) Normal / t / GED (có hoặc không kiểm duyệt).

    ``dist`` và ``nobs`` (số quan sát gồm cả kiểm duyệt) dùng cho ``aic`` / ``bic`` (``nobs <= 0`` gây ``ValueError``);
    ``lower`` / ``upper`` là ngưỡng dùng khi fit, ``pit_values`` lấy làm mặc định."""

    params: dict[str, float]
    loglik: float
    n_censored_low: int
    n_censored_high: int
    censored: pd.Series            # -1: chạm sàn, 0: thường, 1: chạm trần
    cond_vol: pd.Series
    std_resid: pd.Series
    converged: bool
    method: str
    dist: str = "t"
    nobs: int = 0
    lower: float | None = None     # ngưỡng kiểm duyệt dùng khi ước lượng (None: không kiểm duyệt phía đó)
    upper: float | None = None

    @property
    def n_params(self) -> int:
        r"""Số tham số tự do: $(\mu, \omega, a, b)$ cộng tham số hình dạng (t, GED)."""
        return 4 + (self.dist != "normal")

    @property
    def aic(self) -> float:
        r"""$-2\ell + 2k$ (yêu cầu ``nobs > 0``: kết quả không có số quan sát là không hợp lệ)."""
        self._require_nobs()
        return -2.0 * self.loglik + 2.0 * self.n_params

    @property
    def bic(self) -> float:
        r"""$-2\ell + k\ln n$."""
        self._require_nobs()
        return -2.0 * self.loglik + self.n_params * float(np.log(self.nobs))

    def _require_nobs(self) -> None:
        if self.nobs <= 0:
            raise ValueError(f"nobs phải dương để tính AIC/BIC (nhận {self.nobs})")


def _unpack(theta: np.ndarray) -> tuple[float, float, float, float, float]:
    """($\\mu$, $\\omega$, $a$, $b$, tham số hình dạng); Normal không có phần tử cuối nên trả NaN."""
    mu, log_omega, a, b = theta[:4]
    shape = float(theta[4]) if len(theta) > 4 else float("nan")
    return mu, float(np.exp(log_omega)), a, b, shape


# Tham số hình dạng: (cận, giá trị khởi đầu); Normal không có
_SHAPE_SPEC = {"normal": None, "t": (NU_BOUNDS, 6.0), "ged": (GED_NU_BOUNDS, 1.3)}


def fit_censored_garch(r: pd.Series, lower: float | None, upper: float | None,
                       variance_update: str = "conditional", start: dict | None = None,
                       dist: str = "t") -> CensoredGarchResult:
    r"""Ước lượng hợp lý cực đại (L-BFGS-B, vài điểm khởi đầu). ``lower = upper = None`` $\Rightarrow$ GARCH thường.

    ``dist`` $\in$ {``"t"`` (mặc định, như bản cũ), ``"normal"``, ``"ged"``}: phân phối của $z_t$ chuẩn hoá."""
    if variance_update not in ("conditional", "observed"):
        raise ValueError("variance_update phải là 'conditional' hoặc 'observed'")
    _check_dist(dist)
    r = r.dropna().astype(float)
    x = r.to_numpy()
    lo = -np.inf if lower is None else float(lower)
    hi = np.inf if upper is None else float(upper)
    lo_mask, hi_mask = x <= lo, x >= hi
    mid = ~(lo_mask | hi_mask)
    conditional = variance_update == "conditional"
    var0 = float(np.var(x))
    spec = _SHAPE_SPEC[dist]

    def nll(theta: np.ndarray) -> float:
        mu, omega, a, b, shape = _unpack(theta)
        shape = None if spec is None else shape
        if a + b >= 0.9999:
            return 1e10 * (1 + a + b)
        e = x - mu
        sig2 = _variance_path(e, omega, a, b, shape, lo_mask, hi_mask, lo - mu, hi - mu, conditional, dist=dist)
        sd = np.sqrt(sig2)
        ll = np.sum(std_logpdf(e[mid] / sd[mid], dist, shape) - np.log(sd[mid]))
        if hi_mask.any():
            ll += np.sum(std_logsf((hi - mu) / sd[hi_mask], dist, shape))
        if lo_mask.any():
            ll += np.sum(std_logcdf((lo - mu) / sd[lo_mask], dist, shape))
        return -ll if np.isfinite(ll) else 1e10

    bounds = [(-abs(x).mean(), abs(x).mean()), (np.log(var0 * 1e-4), np.log(var0)), (1e-6, 0.5), (0.0, 0.999)]
    if spec is not None:
        bounds.append(spec[0])
    starts = [start] if start else []
    starts += [{"mu": float(np.mean(x[mid])), "omega": var0 * w, "alpha": a0, "beta": 1 - a0 - w,
                "nu": 6.0 if spec is None else spec[1]}
               for w, a0 in ((0.05, 0.08), (0.02, 0.05), (0.15, 0.15))]
    best = None
    for st in starts:
        th0 = np.array([st["mu"], np.log(st["omega"]), st["alpha"], st["beta"]]
                       + ([] if spec is None else [st["nu"]]))
        th0 = np.clip(th0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
        if best.success:                     # điểm khởi đầu sau chỉ dùng khi chưa hội tụ
            break
    mu, omega, a, b, nu = _unpack(best.x)
    shape = None if spec is None else nu
    e = x - mu
    sig2 = _variance_path(e, omega, a, b, shape, lo_mask, hi_mask, lo - mu, hi - mu, conditional, dist=dist)
    sd = np.sqrt(sig2)
    z = e / sd
    if hi_mask.any():
        z[hi_mask] = truncated_moments((hi - mu) / sd[hi_mask], dist, shape, "upper")[0]
    if lo_mask.any():
        z[lo_mask] = truncated_moments((lo - mu) / sd[lo_mask], dist, shape, "lower")[0]
    name = r.name
    cens = pd.Series(np.where(hi_mask, 1, np.where(lo_mask, -1, 0)), index=r.index, name=name)
    method = "plain" if lower is None and upper is None else f"censored_{variance_update}"
    return CensoredGarchResult(
        params={"mu": mu, "omega": omega, "alpha": a, "beta": b, "nu": nu, "persistence": a + b},
        loglik=float(-best.fun), n_censored_low=int(lo_mask.sum()), n_censored_high=int(hi_mask.sum()),
        censored=cens, cond_vol=pd.Series(sd, index=r.index, name=name),
        std_resid=pd.Series(z, index=r.index, name=name), converged=bool(best.success), method=method,
        dist=dist, nobs=int(x.size), lower=None if lower is None else float(lower),
        upper=None if upper is None else float(upper))


_FROM_FIT = object()      # giá trị mặc định: lấy ngưỡng đã lưu trong kết quả fit


def pit_values(result: CensoredGarchResult, lower: float | None | object = _FROM_FIT,
               upper: float | None | object = _FROM_FIT, rng: np.random.Generator | None = None) -> pd.Series:
    r"""PIT ngẫu nhiên hoá $u_t$ (phải $\sim U(0,1)$ nếu mô hình đúng).

    Quan sát thường: $u_t = F(z_t)$; chạm trần: $u_t \sim U(F(a^{hi}_t), 1)$; chạm sàn: $u_t \sim U(0, F(a^{lo}_t))$
    với $a_t = (c - \mu)/\sigma_t$. Kiểm định KS trên $u_t$ là xấp xỉ (bỏ qua sai số ước lượng tham số).

    ``lower`` / ``upper`` mặc định lấy từ ``result.lower`` / ``result.upper`` (ngưỡng đã dùng khi fit); ``rng`` mặc
    định là ``default_rng()`` (không tái lập — nên truyền hạt giống)."""
    lower = result.lower if lower is _FROM_FIT else lower
    upper = result.upper if upper is _FROM_FIT else upper
    rng = np.random.default_rng() if rng is None else rng
    p = result.params
    shape = None if result.dist == "normal" else p["nu"]
    sd = result.cond_vol.to_numpy()
    cens = result.censored.to_numpy()
    u = std_cdf(result.std_resid.to_numpy(), result.dist, shape)
    hi_m, lo_m = cens == 1, cens == -1
    if hi_m.any():
        f_hi = std_cdf((upper - p["mu"]) / sd[hi_m], result.dist, shape)
        u[hi_m] = f_hi + (1.0 - f_hi) * rng.random(int(hi_m.sum()))
    if lo_m.any():
        f_lo = std_cdf((lower - p["mu"]) / sd[lo_m], result.dist, shape)
        u[lo_m] = f_lo * rng.random(int(lo_m.sum()))
    eps = 1e-12
    return pd.Series(np.clip(u, eps, 1.0 - eps), index=result.std_resid.index, name=result.std_resid.name)


def _fit_pair(x: pd.Series, lower: float, upper: float,
              dist: str = "t") -> tuple[CensoredGarchResult, CensoredGarchResult]:
    return fit_censored_garch(x, lower, upper, dist=dist), fit_censored_garch(x, None, None, dist=dist)


def _fit_one(x: pd.Series, lower: float | None, upper: float | None, dist: str) -> CensoredGarchResult:
    return fit_censored_garch(x, lower, upper, dist=dist)


def fit_garch_panel(wide: pd.DataFrame, lower: float | None, upper: float | None, dist: str,
                    n_jobs: int | None = None) -> dict[str, CensoredGarchResult]:
    """Ước lượng GARCH(1,1) ``dist`` cho từng cột (song song); ``lower = upper = None`` $\\Rightarrow$ bản thường."""
    _check_dist(dist)
    res = pmap(_fit_one, [(wide[c].rename(c), lower, upper, dist) for c in wide.columns], n_jobs)
    return {str(c): f for c, f in zip(wide.columns, res)}


def censored_garch_panel(wide: pd.DataFrame, lower: float, upper: float, n_jobs: int | None = None,
                         dist: str = "t") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """GARCH có kiểm duyệt và GARCH thường (phân phối ``dist``, mặc định t) cho mọi mã.

    Trả (phần dư chuẩn hoá bản kiểm duyệt, phần dư bản thường — cùng căn theo ngày chung, bảng tham số).
    """
    _check_dist(dist)
    res = pmap(_fit_pair, [(wide[c].rename(c), lower, upper, dist) for c in wide.columns], n_jobs)
    rows = []
    for col, (cens, plain) in zip(wide.columns, res):
        for fit, model in ((cens, "censored"), (plain, "plain")):
            rows.append({"variable": str(col), "model": model, **fit.params, "loglik": fit.loglik,
                         "n_floor": fit.n_censored_low, "n_ceiling": fit.n_censored_high,
                         "converged": fit.converged})
    z_c = pd.concat([c.std_resid for c, _ in res], axis=1).dropna()
    z_p = pd.concat([p.std_resid for _, p in res], axis=1).dropna()
    return z_c, z_p, pd.DataFrame(rows)
