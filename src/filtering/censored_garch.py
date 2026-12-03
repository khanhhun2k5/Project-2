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


def _variance_path(e: np.ndarray, omega: float, a: float, b: float, nu: float, lo_mask: np.ndarray,
                   hi_mask: np.ndarray, a_lo: float, a_hi: float, conditional: bool,
                   n_iter: int = 3) -> np.ndarray:
    r"""$\sigma_t^2$ với $\tilde\varepsilon^2$ của quan sát kiểm duyệt cập nhật bằng lặp điểm bất động."""
    s0 = float(np.var(e))
    e2 = e ** 2
    sig2 = None
    for _ in range(n_iter if conditional and (lo_mask.any() or hi_mask.any()) else 1):
        if sig2 is not None:
            sd = np.sqrt(sig2)
            e2 = e ** 2
            if hi_mask.any():
                e2[hi_mask] = sig2[hi_mask] * truncated_t_moments(a_hi / sd[hi_mask], nu, "upper")[1]
            if lo_mask.any():
                e2[lo_mask] = sig2[lo_mask] * truncated_t_moments(a_lo / sd[lo_mask], nu, "lower")[1]
        x = omega + a * np.concatenate([[s0], e2[:-1]])
        sig2, _ = signal.lfilter([1.0], [1.0, -b], x, zi=[b * s0])
        sig2 = np.maximum(sig2, 1e-12)
    return sig2


@dataclass(frozen=True)
class CensoredGarchResult:
    """Kết quả ước lượng GARCH(1,1)-t (có hoặc không kiểm duyệt)."""

    params: dict[str, float]
    loglik: float
    n_censored_low: int
    n_censored_high: int
    censored: pd.Series            # -1: chạm sàn, 0: thường, 1: chạm trần
    cond_vol: pd.Series
    std_resid: pd.Series
    converged: bool
    method: str


def _unpack(theta: np.ndarray) -> tuple[float, float, float, float, float]:
    mu, log_omega, a, b, nu = theta
    return mu, float(np.exp(log_omega)), a, b, nu


def fit_censored_garch(r: pd.Series, lower: float | None, upper: float | None,
                       variance_update: str = "conditional", start: dict | None = None) -> CensoredGarchResult:
    r"""Ước lượng hợp lý cực đại (L-BFGS-B, vài điểm khởi đầu). ``lower = upper = None`` $\Rightarrow$ GARCH-t thường."""
    if variance_update not in ("conditional", "observed"):
        raise ValueError("variance_update phải là 'conditional' hoặc 'observed'")
    r = r.dropna().astype(float)
    x = r.to_numpy()
    lo = -np.inf if lower is None else float(lower)
    hi = np.inf if upper is None else float(upper)
    lo_mask, hi_mask = x <= lo, x >= hi
    mid = ~(lo_mask | hi_mask)
    conditional = variance_update == "conditional"
    var0 = float(np.var(x))

    def nll(theta: np.ndarray) -> float:
        mu, omega, a, b, nu = _unpack(theta)
        if a + b >= 0.9999:
            return 1e10 * (1 + a + b)
        e = x - mu
        sig2 = _variance_path(e, omega, a, b, nu, lo_mask, hi_mask, lo - mu, hi - mu, conditional)
        sd = np.sqrt(sig2)
        s = np.sqrt((nu - 2) / nu)
        ll = np.sum(_log_t_std_pdf(e[mid] / sd[mid], nu) - np.log(sd[mid]))
        if hi_mask.any():
            ll += np.sum(stats.t.logsf((hi - mu) / sd[hi_mask] / s, nu))
        if lo_mask.any():
            ll += np.sum(stats.t.logcdf((lo - mu) / sd[lo_mask] / s, nu))
        return -ll if np.isfinite(ll) else 1e10

    bounds = [(-abs(x).mean(), abs(x).mean()), (np.log(var0 * 1e-4), np.log(var0)), (1e-6, 0.5), (0.0, 0.999),
              NU_BOUNDS]
    starts = [start] if start else []
    starts += [{"mu": float(np.mean(x[mid])), "omega": var0 * w, "alpha": a0, "beta": 1 - a0 - w, "nu": 6.0}
               for w, a0 in ((0.05, 0.08), (0.02, 0.05), (0.15, 0.15))]
    best = None
    for st in starts:
        th0 = np.array([st["mu"], np.log(st["omega"]), st["alpha"], st["beta"], st["nu"]])
        th0 = np.clip(th0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
        if best.success:                     # điểm khởi đầu sau chỉ dùng khi chưa hội tụ
            break
    mu, omega, a, b, nu = _unpack(best.x)
    e = x - mu
    sig2 = _variance_path(e, omega, a, b, nu, lo_mask, hi_mask, lo - mu, hi - mu, conditional)
    sd = np.sqrt(sig2)
    z = e / sd
    if hi_mask.any():
        z[hi_mask] = truncated_t_moments((hi - mu) / sd[hi_mask], nu, "upper")[0]
    if lo_mask.any():
        z[lo_mask] = truncated_t_moments((lo - mu) / sd[lo_mask], nu, "lower")[0]
    name = r.name
    cens = pd.Series(np.where(hi_mask, 1, np.where(lo_mask, -1, 0)), index=r.index, name=name)
    method = "plain" if lower is None and upper is None else f"censored_{variance_update}"
    return CensoredGarchResult(
        params={"mu": mu, "omega": omega, "alpha": a, "beta": b, "nu": nu, "persistence": a + b},
        loglik=float(-best.fun), n_censored_low=int(lo_mask.sum()), n_censored_high=int(hi_mask.sum()),
        censored=cens, cond_vol=pd.Series(sd, index=r.index, name=name),
        std_resid=pd.Series(z, index=r.index, name=name), converged=bool(best.success), method=method)


def _fit_pair(x: pd.Series, lower: float, upper: float) -> tuple[CensoredGarchResult, CensoredGarchResult]:
    return fit_censored_garch(x, lower, upper), fit_censored_garch(x, None, None)


def censored_garch_panel(wide: pd.DataFrame, lower: float, upper: float,
                         n_jobs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """GARCH-t có kiểm duyệt và GARCH-t thường cho mọi mã.

    Trả (phần dư chuẩn hoá bản kiểm duyệt, phần dư bản thường — cùng căn theo ngày chung, bảng tham số).
    """
    res = pmap(_fit_pair, [(wide[c].rename(c), lower, upper) for c in wide.columns], n_jobs)
    rows = []
    for col, (cens, plain) in zip(wide.columns, res):
        for fit, model in ((cens, "censored"), (plain, "plain")):
            rows.append({"variable": str(col), "model": model, **fit.params, "loglik": fit.loglik,
                         "n_floor": fit.n_censored_low, "n_ceiling": fit.n_censored_high,
                         "converged": fit.converged})
    z_c = pd.concat([c.std_resid for c, _ in res], axis=1).dropna()
    z_p = pd.concat([p.std_resid for _, p in res], axis=1).dropna()
    return z_c, z_p, pd.DataFrame(rows)
