r"""Lọc chuỗi thời gian đơn biến trước EASE: AR, ARMA và GARCH(1,1).

Quy trình hai bước cho từng mã $j$:

1. Mô hình trung bình ARMA$(p, q)$ chọn bậc theo BIC (``statsmodels`` ARIMA với hằng số),
   phần dư $e_{j,t}$.
2. Nếu mã có **cụm biến động** (kiểm định như EDA: Ljung–Box trên $r^2$ và ARCH-LM của Engle),
   ước lượng GARCH(1,1) với đổi mới Student-t chuẩn hoá trên $e_{j,t}$ (``arch``) và dùng phần dư
   chuẩn hoá $z_{j,t} = e_{j,t}/\hat\sigma_{j,t}$; ngược lại dùng $e_{j,t}/\mathrm{sd}(e_j)$.

Phần dư (``FilteredPanel.residuals``) là đầu vào của EASE thay cho lợi suất gốc.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.parallel import pmap
from ..eda_stats import dependence_tests

SPECS: dict[str, tuple[str, bool]] = {          # spec -> (mô hình trung bình, có GARCH)
    "ar": ("ar", False), "arma": ("arma", False), "ar_garch": ("ar", True), "arma_garch": ("arma", True),
}
SCALE = 100.0                                  # nhân lợi suất khi ước lượng GARCH cho ổn định số


def volatility_clustering_tests(wide: pd.DataFrame, lags: int = 10, level: float = 0.05) -> pd.DataFrame:
    r"""Kiểm định cụm biến động theo đúng EDA (Ljung–Box cho $r$ và $r^2$) + ARCH-LM của Engle.

    ``clustering`` = cả Ljung–Box trên $r^2$ lẫn ARCH-LM bác bỏ ở mức ``level``.
    """
    from statsmodels.stats.diagnostic import het_arch
    lb = dependence_tests(wide, lags=lags).set_index("symbol")
    rows = []
    for col in wide.columns:
        r = wide[col].dropna().to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arch_p = float(het_arch(r - r.mean(), nlags=lags)[1])
        rows.append({"variable": str(col), "lb_r_p": float(lb.loc[col, "lb_r_pvalue"]),
                     "lb_sq_p": float(lb.loc[col, "lb_r2_pvalue"]), "arch_lm_p": arch_p})
    out = pd.DataFrame(rows)
    out["clustering"] = (out["lb_sq_p"] < level) & (out["arch_lm_p"] < level)
    return out


@dataclass(frozen=True)
class UnivariateFit:
    """Kết quả lọc một chuỗi."""

    variable: str
    mean_model: str
    ar_order: int
    ma_order: int
    vol_model: str
    params: dict[str, float]
    bic_mean: float
    resid: pd.Series
    std_resid: pd.Series
    cond_vol: pd.Series | None = None
    persistence: float | None = None
    nu: float | None = None
    loglik_vol: float | None = None
    converged: bool = True
    notes: tuple[str, ...] = field(default_factory=tuple)


def _fit_arma(x: pd.Series, p: int, q: int):
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(x.to_numpy(dtype=float), order=(p, 0, q), trend="c").fit()


def fit_univariate(x: pd.Series, mean: str = "arma", vol: str = "none", max_p: int = 2, max_q: int = 2,
                   dist: str = "t") -> UnivariateFit:
    r"""Lọc một chuỗi: ARMA$(p,q)$ theo BIC (``mean`` = "none" | "ar" | "arma"), rồi GARCH(1,1) nếu ``vol="garch"``."""
    x = x.dropna().astype(float)
    name = str(x.name)
    notes: list[str] = []
    if mean == "none":
        best, (p, q), bic = None, (0, 0), np.nan
        resid = x - x.mean()
    else:
        qs = range(max_q + 1) if mean == "arma" else (0,)
        best, bic, (p, q) = None, np.inf, (0, 0)
        for pp in range(max_p + 1):
            for qq in qs:
                try:
                    fit = _fit_arma(x, pp, qq)
                except Exception as err:          # bậc không ước lượng được: bỏ qua
                    notes.append(f"ARMA({pp},{qq}) lỗi: {err}")
                    continue
                if fit.bic < bic:
                    best, bic, (p, q) = fit, float(fit.bic), (pp, qq)
        if best is None:
            raise RuntimeError(f"Không ước lượng được ARMA cho {name}")
        resid = pd.Series(best.resid, index=x.index)
    params = {} if best is None else {k: float(v) for k, v in zip(best.param_names, best.params)}
    if vol == "none":
        std = resid / resid.std(ddof=1)
        return UnivariateFit(name, mean, p, q, "none", params, bic, resid.rename(name), std.rename(name),
                             notes=tuple(notes))
    from arch import arch_model
    am = arch_model(resid.to_numpy() * SCALE, mean="Zero", vol="GARCH", p=1, q=1, dist=dist)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off")
    converged = int(res.convergence_flag) == 0
    gp = {f"garch_{k}": float(v) for k, v in res.params.items()}
    a, b = gp.get("garch_alpha[1]", np.nan), gp.get("garch_beta[1]", np.nan)
    vol_s = pd.Series(np.asarray(res.conditional_volatility) / SCALE, index=x.index, name=name)
    std = (resid / vol_s).rename(name)
    return UnivariateFit(name, mean, p, q, "garch", {**params, **gp}, bic, resid.rename(name), std, vol_s,
                         persistence=float(a + b), nu=gp.get("garch_nu"), loglik_vol=float(res.loglikelihood),
                         converged=converged, notes=tuple(notes))


@dataclass(frozen=True)
class FilteredPanel:
    """Phần dư chuẩn hoá của mọi mã (căn theo ngày chung) + chi tiết từng mô hình."""

    spec: str
    residuals: pd.DataFrame
    fits: dict[str, UnivariateFit]
    table: pd.DataFrame


def _fit_column(x: pd.Series, mean: str, vol: str) -> UnivariateFit:
    return fit_univariate(x, mean=mean, vol=vol)


def filter_panel(wide: pd.DataFrame, spec: str, clustering: pd.Series | None = None,
                 n_jobs: int | None = None) -> FilteredPanel:
    r"""Lọc mọi cột của ``wide`` theo ``spec`` $\in$ {"ar", "arma", "ar_garch", "arma_garch"}.

    Với ``*_garch``: GARCH chỉ áp cho mã có ``clustering[mã]`` đúng (None $\Rightarrow$ mọi mã).
    """
    if spec not in SPECS:
        raise ValueError(f"spec phải thuộc {sorted(SPECS)}")
    mean, garch = SPECS[spec]
    tasks = []
    for col in wide.columns:
        use = garch and (clustering is None or bool(clustering.get(col, False)))
        tasks.append((wide[col].rename(col), mean, "garch" if use else "none"))
    fits = pmap(_fit_column, tasks, n_jobs)
    fits = {f.variable: f for f in fits}
    resid = pd.concat([f.std_resid for f in fits.values()], axis=1).dropna()
    resid.columns.name = wide.columns.name
    table = pd.DataFrame([{"variable": v, "mean_model": f.mean_model, "p": f.ar_order, "q": f.ma_order,
                           "vol_model": f.vol_model, "persistence": f.persistence, "nu": f.nu,
                           "bic_mean": f.bic_mean, "converged": f.converged} for v, f in fits.items()])
    return FilteredPanel(spec, resid, fits, table)
