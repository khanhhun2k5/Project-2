r"""(C1) Lọc Censored GARCH(1,1) với phần dư Normal / Student-$t$ / GED: so sánh, chọn phân phối, PIT, QQ.

Mỗi mã được ước lượng $3 \times 2$ lần (3 phân phối $\times$ có / không kiểm duyệt biên độ $\pm 6.75\%$). Kết quả dạng dài
được đệm parquet qua ``cached_frame``; ``FilterBundle`` dựng lại các ``CensoredGarchResult`` từ đệm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from ..core.cache import cached_frame, data_fingerprint
from ..core.logging import timed_step
from ..core.parallel import pmap
from ..filtering import (
    DISTS,
    CensoredGarchResult,
    fit_censored_garch,
    pit_values,
    std_logcdf,
    std_logpdf,
    std_logsf,
    truncated_moments,
)
from ..plotting import PALETTE, create_subplots, panel_label
from ..reporting import ReportWriter
from .common import CGEASE_CACHE_VERSION, DIST_COLORS, DIST_VI, MODEL_VI, _w, limits

MODELS: tuple[str, ...] = ("censored", "plain")
PARAM_COLS = ("mu", "omega", "alpha", "beta", "nu", "persistence")
LEFT_TAIL_LEVEL = 0.10        # đuôi trái = 10% quan sát có lợi suất thấp nhất (gồm cả các phiên chạm sàn)
ZERO_TOL = 1e-6               # |lợi suất| < ZERO_TOL coi là phiên không đổi giá


def bundle_key(dist: str, model: str) -> str:
    """Khoá của một cấu hình lọc, vd. ``"t_censored"``."""
    return f"{dist}_{model}"


@dataclass(frozen=True)
class FilterBundle:
    r"""Kết quả lọc mọi mã $\times$ phân phối $\times$ {kiểm duyệt, thường}.

    ``fits[key][mã]``: ``CensoredGarchResult``; ``z[key]``, ``sigma[key]``: phần dư chuẩn hoá và $\sigma_t$ (cột = mã);
    ``censored``: mặt nạ phiên chạm biên của dữ liệu gốc; ``table``: một dòng mỗi lần fit."""

    data: pd.DataFrame
    fits: dict[str, dict[str, CensoredGarchResult]]
    z: dict[str, pd.DataFrame]
    sigma: dict[str, pd.DataFrame]
    censored: pd.DataFrame
    table: pd.DataFrame
    limits: tuple[float, float]

    @property
    def variables(self) -> list[str]:
        return [str(c) for c in self.data.columns]

    @property
    def dists(self) -> tuple[str, ...]:
        return tuple(d for d in DISTS if bundle_key(d, "censored") in self.fits)


def _fit_task(x: pd.Series, lower: float | None, upper: float | None, dist: str) -> CensoredGarchResult:
    return fit_censored_garch(x, lower, upper, dist=dist)


def _fit_long(data: pd.DataFrame, dists: tuple[str, ...], bounds: tuple[float, float],
              n_jobs: int | None) -> pd.DataFrame:
    """Ước lượng mọi cấu hình rồi gộp thành bảng dài (một dòng mỗi (mã, ngày, cấu hình))."""
    specs = [(d, m) for d in dists for m in MODELS]
    tasks = [(data[c].rename(str(c)), *(bounds if m == "censored" else (None, None)), d)
             for d, m in specs for c in data.columns]
    fits = pmap(_fit_task, tasks, n_jobs)
    frames = []
    for (d, m), start in zip(specs, range(0, len(tasks), data.shape[1])):
        for res, c in zip(fits[start:start + data.shape[1]], data.columns):
            n = len(res.std_resid)
            frames.append(pd.DataFrame({
                "dist": d, "model": m, "variable": str(c), "time": res.std_resid.index,
                "z": res.std_resid.to_numpy(), "sigma": res.cond_vol.to_numpy(), "cens": res.censored.to_numpy(),
                **{k: res.params[k] for k in PARAM_COLS}, "loglik": res.loglik, "converged": res.converged,
                "n_floor": res.n_censored_low, "n_ceiling": res.n_censored_high, "nobs": res.nobs,
                "lower": np.nan if res.lower is None else res.lower,
                "upper": np.nan if res.upper is None else res.upper,
                "method": res.method, "n": n}))
    return pd.concat(frames, ignore_index=True)


def _result_from_rows(g: pd.DataFrame) -> CensoredGarchResult:
    head = g.iloc[0]
    idx = pd.DatetimeIndex(g["time"])
    name = head["variable"]
    return CensoredGarchResult(
        params={k: float(head[k]) for k in PARAM_COLS}, loglik=float(head["loglik"]),
        n_censored_low=int(head["n_floor"]), n_censored_high=int(head["n_ceiling"]),
        censored=pd.Series(g["cens"].to_numpy(), index=idx, name=name),
        cond_vol=pd.Series(g["sigma"].to_numpy(), index=idx, name=name),
        std_resid=pd.Series(g["z"].to_numpy(), index=idx, name=name), converged=bool(head["converged"]),
        method=str(head["method"]), dist=str(head["dist"]), nobs=int(head["nobs"]),
        lower=None if np.isnan(head["lower"]) else float(head["lower"]),
        upper=None if np.isnan(head["upper"]) else float(head["upper"]))


def fit_filter_bundle(data: pd.DataFrame, dists: tuple[str, ...] = DISTS, n_jobs: int | None = None,
                      use_cache: bool | None = None) -> FilterBundle:
    r"""Lọc mọi cột của ``data`` (lợi suất log, $n \times p$) bằng GARCH(1,1) ``dists`` $\times$ {kiểm duyệt, thường}.

    ``use_cache=None`` theo ``config.RUN.cache``. Khoá đệm gồm vân tay dữ liệu, ``dists``, ngưỡng kiểm duyệt
    và ``CGEASE_CACHE_VERSION`` (``n_jobs`` không thuộc khoá)."""
    bounds = limits()
    names = [str(c) for c in data.columns]
    spec = {"data": data_fingerprint(data), "dists": list(dists), "limits": list(bounds)}
    long = cached_frame("cgease_filter", spec, lambda: _fit_long(data, tuple(dists), bounds, n_jobs),
                        CGEASE_CACHE_VERSION, enabled=use_cache,
                        validate=lambda f: set(f["variable"]) == set(names) and set(f["dist"]) == set(dists))
    fits: dict[str, dict[str, CensoredGarchResult]] = {}
    z: dict[str, pd.DataFrame] = {}
    sigma: dict[str, pd.DataFrame] = {}
    rows = []
    for d in dists:
        for m in MODELS:
            sub = long[(long["dist"] == d) & (long["model"] == m)]
            res = {v: _result_from_rows(sub[sub["variable"] == v]) for v in names}
            key = bundle_key(d, m)
            fits[key] = res
            z[key] = pd.concat([res[v].std_resid for v in names], axis=1)
            sigma[key] = pd.concat([res[v].cond_vol for v in names], axis=1)
            rows += [{"variable": v, "dist": d, "model": m, **r.params, "loglik": r.loglik,
                      "n_floor": r.n_censored_low, "n_ceiling": r.n_censored_high, "converged": r.converged}
                     for v, r in res.items()]
    lo, hi = bounds
    arr = data.to_numpy(dtype=float)
    censored = pd.DataFrame((arr <= lo) | (arr >= hi), index=data.index, columns=names)
    return FilterBundle(data=data, fits=fits, z=z, sigma=sigma, censored=censored, table=pd.DataFrame(rows),
                        limits=bounds)


def dist_criteria(bundle: FilterBundle) -> pd.DataFrame:
    r"""loglik, AIC, BIC, số tham số và $\Delta$BIC (so với phân phối tốt nhất cùng mã, cùng mô hình)."""
    rows = [{"variable": v, "dist": r.dist, "model": m, "loglik": r.loglik, "aic": r.aic, "bic": r.bic,
             "n_params": r.n_params, "nu": r.params["nu"], "converged": r.converged,
             "n_floor": r.n_censored_low, "n_ceiling": r.n_censored_high}
            for key, res in bundle.fits.items() for v, r in res.items()
            for m in [key.split("_", 1)[1]]]
    out = pd.DataFrame(rows)
    out["delta_bic"] = out["bic"] - out.groupby(["variable", "model"])["bic"].transform("min")
    return out


def per_obs_loglik(res: CensoredGarchResult, x: np.ndarray | pd.Series) -> np.ndarray:
    r"""Đóng góp log-likelihood của từng quan sát (cùng công thức với ``fit_censored_garch``): phiên thường
    $\log f(z_t)-\log\sigma_t$, chạm sàn $\log F(a_t)$, chạm trần $\log(1-F(a_t))$. Tổng bằng ``res.loglik``."""
    x = np.asarray(x, dtype=float)
    mu, sd, shape = res.params["mu"], res.cond_vol.to_numpy(), _shape(res)
    cens = res.censored.to_numpy()
    if x.shape != sd.shape:
        raise ValueError("x phải cùng độ dài với kết quả lọc")
    ll = std_logpdf((x - mu) / sd, res.dist, shape) - np.log(sd)
    lo, hi = cens == -1, cens == 1
    if lo.any():
        ll[lo] = std_logcdf((res.lower - mu) / sd[lo], res.dist, shape)
    if hi.any():
        ll[hi] = std_logsf((res.upper - mu) / sd[hi], res.dist, shape)
    return ll


def left_tail_score(res: CensoredGarchResult, x: np.ndarray | pd.Series, level: float = LEFT_TAIL_LEVEL) -> float:
    r"""Điểm log-likelihood có kiểm duyệt ở đuôi trái (Diks, Panchenko và van Dijk 2011):
    $S=\sum_t \mathbf 1(x_t\le q)\log f_t(x_t)+\mathbf 1(x_t>q)\log\bigl(1-F_t(q)\bigr)$, $q$ = phân vị ``level`` của $x$
    (cùng $q$ cho mọi phân phối nên so sánh được; phiên chạm sàn đóng góp $\log F_t(\text{sàn})$). Khối lợi suất bằng 0
    nằm ở phần $x>q$ nên chỉ đóng góp qua xác suất vượt $q$, không chi phối ``S``. Càng lớn càng tốt."""
    if not 0.0 < level < 1.0:
        raise ValueError("level phải thuộc (0, 1)")
    x = np.asarray(x, dtype=float)
    q = float(np.quantile(x, level))
    ll = per_obs_loglik(res, x)
    tail = x <= q
    sd = res.cond_vol.to_numpy()
    sf = std_logsf((q - res.params["mu"]) / sd[~tail], res.dist, _shape(res))
    return float(ll[tail].sum() + sf.sum())


def tail_criteria(bundle: FilterBundle, level: float = LEFT_TAIL_LEVEL, zero_tol: float = ZERO_TOL) -> pd.DataFrame:
    r"""Tiêu chí đuôi trái và BIC tính lại khi bỏ các phiên lợi suất bằng 0 (theo mã, phân phối, mô hình).

    ``tail_score``: ``left_tail_score``; ``delta_tail`` = (điểm tốt nhất của mã) $-$ điểm; ``bic_nonzero``:
    $-2\sum_{x_t\neq 0}\ell_t + k\ln n_{\neq 0}$ với THAM SỐ GIỮ NGUYÊN từ lần fit đầy đủ (không fit lại: bỏ phiên sẽ phá
    cấu trúc chuỗi của GARCH) — chỉ cho biết khối 0 ảnh hưởng thế nào tới xếp hạng, không phải BIC của một mô hình mới."""
    rows = []
    for key, res in bundle.fits.items():
        d, m = key.split("_", 1)
        for v, r in res.items():
            x = bundle.data[v].reindex(r.std_resid.index).to_numpy(dtype=float)
            zero = np.abs(x) < zero_tol
            ll = per_obs_loglik(r, x)
            n_nz = int((~zero).sum())
            rows.append({"variable": v, "dist": d, "model": m, "tail_score": left_tail_score(r, x, level),
                         "frac_zero": float(zero.mean()), "mu": r.params["mu"], "nu": r.params["nu"],
                         "bic_nonzero": -2.0 * float(ll[~zero].sum()) + r.n_params * float(np.log(max(n_nz, 1)))})
    out = pd.DataFrame(rows)
    grp = out.groupby(["variable", "model"])
    out["delta_tail"] = grp["tail_score"].transform("max") - out["tail_score"]
    out["delta_bic_nonzero"] = out["bic_nonzero"] - grp["bic_nonzero"].transform("min")
    return out


def select_dist(bundle: FilterBundle, mode: str = "tail", model: str = "censored") -> pd.Series:
    r"""Phân phối được chọn cho từng mã (chỉ số = tên mã).

    * ``"tail"`` (biến thể CHÍNH): điểm log-likelihood có kiểm duyệt ở đuôi trái lớn nhất (``left_tail_score``), vì mục tiêu
      của EASE là đuôi trái; BIC toàn phần bị khối lợi suất bằng 0 (cỡ 9% số phiên) chi phối.
    * ``"bic"``: argmin BIC từng mã; ``"bic_nonzero"``: argmin BIC tính lại khi bỏ phiên lợi suất bằng 0 (tham số giữ nguyên);
    * ``"common"``: một phân phối chung = argmin tổng BIC.

    Không dùng AIC để chọn (cùng $n$, chênh số tham số chỉ 1)."""
    if mode not in ("tail", "bic", "bic_nonzero", "common"):
        raise ValueError("mode phải là 'tail', 'bic', 'bic_nonzero' hoặc 'common'")
    if mode in ("tail", "bic_nonzero"):
        crit = tail_criteria(bundle)
        crit = crit[crit["model"] == model]
        col, pick = ("tail_score", "idxmax") if mode == "tail" else ("bic_nonzero", "idxmin")
        wide = crit.pivot(index="variable", columns="dist", values=col).reindex(bundle.variables)
        return getattr(wide, pick)(axis=1).rename("dist")
    crit = dist_criteria(bundle)
    crit = crit[crit["model"] == model]
    if mode == "bic":
        wide = crit.pivot(index="variable", columns="dist", values="bic").reindex(bundle.variables)
        return wide.idxmin(axis=1).rename("dist")
    best = crit.groupby("dist")["bic"].sum().idxmin()
    return pd.Series(best, index=bundle.variables, name="dist")


def assemble(bundle: FilterBundle, dists: pd.Series | str, model: str = "censored"
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    r"""Ghép $Z$, $\sigma$ và $\mu$ theo phân phối của từng mã (``dists``: Series theo mã hoặc một chuỗi chung)."""
    pick = pd.Series(dists, index=bundle.variables) if isinstance(dists, str) else dists
    z = pd.concat([bundle.z[bundle_key(pick[v], model)][v] for v in bundle.variables], axis=1)
    s = pd.concat([bundle.sigma[bundle_key(pick[v], model)][v] for v in bundle.variables], axis=1)
    mu = pd.Series({v: bundle.fits[bundle_key(pick[v], model)][v].params["mu"] for v in bundle.variables})
    return z, s, mu


def pit_table(bundle: FilterBundle, seed: int = config.CGEASE_SEED
              ) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.Series]]:
    r"""PIT ngẫu nhiên hoá và KS với $U(0,1)$ cho mọi mã $\times$ phân phối $\times$ mô hình.

    Trả (bảng ``ks_stat``, ``ks_p``; PIT của mô hình kiểm duyệt theo khoá (phân phối, mã)). p-value xấp xỉ (bỏ qua sai
    số ước lượng tham số)."""
    rows, series = [], {}
    for i, (key, res) in enumerate(bundle.fits.items()):
        d, m = key.split("_", 1)
        for j, (v, r) in enumerate(res.items()):
            u = pit_values(r, rng=np.random.default_rng(np.random.SeedSequence([seed, i, j])))
            ks = stats.kstest(u.to_numpy(), "uniform")
            rows.append({"variable": v, "dist": d, "model": m, "ks_stat": float(ks.statistic),
                         "ks_p": float(ks.pvalue), "n": len(u)})
            if m == "censored":
                series[(d, v)] = u
    return pd.DataFrame(rows), series


def rep_symbols(bundle: FilterBundle, n: int = 3) -> list[str]:
    """Các mã đại diện: nhiều phiên chạm biên nhất (nơi kiểm duyệt quan trọng nhất)."""
    return bundle.censored.sum().sort_values(ascending=False, kind="stable").index[:n].tolist()


def _shape(res: CensoredGarchResult) -> float | None:
    return None if res.dist == "normal" else res.params["nu"]


# ===========================================================================
# Bước C1
# ===========================================================================

@timed_step()
def stepC1_params(bundle: FilterBundle, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""Bảng tham số GARCH theo mã $\times$ phân phối $\times$ mô hình (C1a)."""
    w = _w(writer)
    tab = bundle.table.sort_values(["variable", "dist", "model"]).reset_index(drop=True)
    w.save_table(tab, "C1a_tham_so",
                 r"Tham số GARCH(1,1) theo mã, phân phối (Normal, $t$, GED) và mô hình (kiểm duyệt / thường); "
                 r"$\nu$ là bậc tự do ($t$) hoặc tham số hình dạng (GED)")
    return {"table": tab}


@timed_step()
def stepC1_criteria(bundle: FilterBundle, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""loglik / AIC / BIC, tiêu chí đuôi trái và lựa chọn phân phối (C1b, C1c, C1j) và hình $\Delta$BIC (C1d).

    Bảng BIC toàn phần giữ để đối chiếu; phân phối CHÍNH được chọn theo điểm đuôi trái (``select_dist(..., "tail")``)."""
    w = _w(writer)
    crit = dist_criteria(bundle)
    tail = tail_criteria(bundle)
    per = select_dist(bundle, "bic")
    per_tail = select_dist(bundle, "tail")
    per_nz = select_dist(bundle, "bic_nonzero")
    common = select_dist(bundle, "common").iloc[0]
    rows = []
    for v in bundle.variables:
        row = {"variable": v}
        for m in MODELS:
            s = crit[(crit["variable"] == v) & (crit["model"] == m)].set_index("dist")
            row[f"bic_{m}"] = s["bic"].idxmin()
            row[f"delta_bic_{m}"] = float(s["bic"].max() - s["bic"].min())
        row["tail_censored"] = per_tail[v]
        row["bic_nonzero_censored"] = per_nz[v]
        row["bic_censored_chung"] = common
        rows.append(row)
    sel = pd.DataFrame(rows)
    totals = crit.groupby(["model", "dist"])["bic"].sum().unstack("dist").reset_index()
    w.save_table(crit.sort_values(["variable", "model", "dist"]), "C1b_loglik_aic_bic",
                 r"Log-likelihood, AIC, BIC và $\Delta$BIC (so với phân phối tốt nhất cùng mã, cùng mô hình)")
    w.save_table(sel, "C1c_chon_phan_phoi",
                 r"Phân phối được chọn theo BIC toàn phần, theo điểm đuôi trái (biến thể chính), theo BIC bỏ phiên lợi suất bằng 0, "
                 r"$\max-\min$ BIC giữa ba phân phối và phân phối chung (tổng BIC nhỏ nhất)")
    w.save_table(tail.sort_values(["variable", "model", "dist"]), "C1j_tieu_chi_duoi_trai",
                 rf"Điểm log-likelihood kiểm duyệt ở đuôi trái ({LEFT_TAIL_LEVEL:.0%} thấp nhất; lớn hơn = tốt hơn), "
                 r"tỷ lệ phiên lợi suất bằng 0 và BIC tính lại khi bỏ các phiên đó (tham số giữ nguyên)")
    fig, axes = create_subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
    names = bundle.variables
    y = np.arange(len(names))
    for ax, m, letter in zip(axes, MODELS, "ab"):
        for d in bundle.dists:
            s = crit[(crit["dist"] == d) & (crit["model"] == m)].set_index("variable").reindex(names)
            ax.plot(s["delta_bic"], y, "o", ms=7, color=DIST_COLORS[d], label=DIST_VI[d])
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.axvline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_xlabel(r"$\Delta$BIC so với phân phối tốt nhất của mã")
        ax.set_title(f"Mô hình {MODEL_VI[m].lower()}")
        panel_label(ax, letter)
    axes[0].set_ylabel("Mã cổ phiếu")
    axes[0].legend(loc="lower right")
    w.save_figure(fig, "C1d_delta_bic", r"$\Delta$BIC của ba phân phối nhiễu theo mã: (a) GARCH kiểm duyệt, (b) GARCH thường")
    return {"criteria": crit, "selection": sel, "per_variable": per, "per_tail": per_tail, "per_nonzero": per_nz,
            "common": common, "totals": totals, "tail": tail}


def qq_points(res: CensoredGarchResult, n_tail: float = 0.05, seed: int = config.CGEASE_SEED
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""QQ của $\Phi^{-1}(u_t)$ (PIT ngẫu nhiên hoá, ``pit_values``) so với $N(0,1)$ và cặp $|\cdot|$ của đuôi trái ``n_tail``.

    Dùng PIT nên đúng cả khi ngưỡng chuẩn hoá $a_t=(c-\mu)/\sigma_t$ đổi theo thời gian (phiên chạm sàn không còn là
    ``n_low`` giá trị nhỏ nhất của $z$). Mô hình đúng $\Rightarrow$ các điểm nằm trên đường chéo. Trả
    (lý thuyết, mẫu, lý thuyết đuôi trái, mẫu đuôi trái)."""
    u = pit_values(res, rng=np.random.default_rng(np.random.SeedSequence([seed, 7])))
    q = np.sort(stats.norm.ppf(u.to_numpy()))
    n = q.size
    th = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    k = max(int(n_tail * n), 5)
    left_th, left_emp = -th[:k], -q[:k]
    ok = (left_th > 0) & (left_emp > 0)
    return th, q, left_th[ok], left_emp[ok]


def _plain_log_ticks(ax) -> None:
    """Nhãn trục log dạng số thường tại vài mốc (tránh nhãn $10^k$ chồng chữ khi khoảng giá trị hẹp)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        ticks = [t for t in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6) if lim[0] <= t <= lim[1]]
        axis.set_ticks(ticks)
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


@timed_step()
def stepC1_qq(bundle: FilterBundle, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""QQ của phần dư chuẩn hoá (quan sát thường) cho 3 mã đại diện $\times$ 3 phân phối, hàng cuối: đuôi trái log–log."""
    w = _w(writer)
    reps = rep_symbols(bundle)
    dists = bundle.dists
    nr = len(reps) + 1
    fig, axes = create_subplots(nr, len(dists), figsize=(4.4 * len(dists), 3.9 * nr))
    axes = axes.reshape(nr, len(dists))
    colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"], PALETTE["red_strong"]]
    for c, d in enumerate(dists):
        for r, v in enumerate(reps):
            res = bundle.fits[bundle_key(d, "censored")][v]
            th, zs, _, _ = qq_points(res)
            ax = axes[r, c]
            ax.plot(th, zs, ".", ms=3, color=DIST_COLORS[d])
            lim = [min(th.min(), zs.min()), max(th.max(), zs.max())]
            ax.plot(lim, lim, "--", color=PALETTE["ink"], lw=1)
            ax.set_xlabel(r"Phân vị $N(0,1)$")
            ax.set_ylabel(rf"$\Phi^{{-1}}$(PIT) — {v}")
            if r == 0:
                ax.set_title(DIST_VI[d])
            panel_label(ax, "abcdefghijkl"[r * len(dists) + c])
        ax = axes[nr - 1, c]
        for color, v in zip(colors, reps):
            _, _, lt, le = qq_points(bundle.fits[bundle_key(d, "censored")][v])
            ax.loglog(lt, le, ".", ms=3.5, color=color, label=v)
        lo_lim = ax.get_xlim()
        ax.plot(lo_lim, lo_lim, "--", color=PALETTE["ink"], lw=1)
        _plain_log_ticks(ax)
        ax.set_xlabel(r"Phân vị lý thuyết $|\Phi^{-1}|$, đuôi trái (log)")
        ax.set_ylabel(r"Phân vị mẫu $|\Phi^{-1}(\mathrm{PIT})|$ (log)")
        panel_label(ax, "abcdefghijkl"[(nr - 1) * len(dists) + c])
        if c == 0:
            ax.legend(fontsize=9)
    w.save_figure(fig, "C1e_qq",
                  r"QQ của $\Phi^{-1}$(PIT ngẫu nhiên hoá) so với $N(0,1)$ theo phân phối (mọi phiên, kể cả chạm biên); hàng cuối: đuôi trái 5% theo thang log–log")
    return {"reps": reps}


@timed_step()
def stepC1_pit(bundle: FilterBundle, writer: ReportWriter | None = None,
               seed: int = config.CGEASE_SEED) -> dict[str, object]:
    r"""Histogram PIT ngẫu nhiên hoá và kiểm định KS (C1f, C1g)."""
    w = _w(writer)
    tab, pit = pit_table(bundle, seed)
    w.save_table(tab.sort_values(["variable", "model", "dist"]), "C1g_pit_ks",
                 r"Kiểm định Kolmogorov–Smirnov của PIT ngẫu nhiên hoá với $U(0,1)$ (p-value xấp xỉ, bỏ qua sai số ước lượng tham số)")
    dists = bundle.dists
    fig, axes = create_subplots(1, len(dists) + 1, figsize=(4.2 * (len(dists) + 1), 4.2))
    for ax, d, letter in zip(axes, dists, "abc"):
        u = np.concatenate([pit[(d, v)].to_numpy() for v in bundle.variables])
        ax.hist(u, bins=20, range=(0, 1), density=True, color=DIST_COLORS[d], alpha=0.85, edgecolor="white")
        ax.axhline(1.0, color=PALETTE["ink"], ls="--", lw=1.2)
        ax.set_xlabel(r"PIT $u_t$")
        ax.set_ylabel("Mật độ")
        ax.set_title(f"{DIST_VI[d]} (gộp {len(bundle.variables)} mã)")
        panel_label(ax, letter)
    ax = axes[len(dists)]
    cens = tab[tab["model"] == "censored"]
    names = bundle.variables
    for d in dists:
        s = cens[cens["dist"] == d].set_index("variable").reindex(names)
        ax.plot(s["ks_stat"], np.arange(len(names)), "o", color=DIST_COLORS[d], label=DIST_VI[d])
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Thống kê KS (mô hình kiểm duyệt)")
    ax.set_ylabel("Mã cổ phiếu")
    ax.legend()
    panel_label(ax, "d")
    w.save_figure(fig, "C1f_pit_hist",
                  r"Histogram PIT ngẫu nhiên hoá của GARCH kiểm duyệt theo phân phối (a–c) và thống kê KS theo mã (d)")
    return {"table": tab, "pit": pit}


@timed_step()
def stepC1_volatility(bundle: FilterBundle, writer: ReportWriter | None = None,
                      window: int = 250) -> dict[str, object]:
    r"""$\sigma_t$ của GARCH kiểm duyệt so với thường quanh các phiên chạm biên (C1h)."""
    w = _w(writer)
    best = select_dist(bundle, "tail")
    v = rep_symbols(bundle, 1)[0]
    d = best[v]
    sc, sp = bundle.sigma[bundle_key(d, "censored")][v] * 100, bundle.sigma[bundle_key(d, "plain")][v] * 100
    cens = bundle.censored[v].to_numpy()
    roll = pd.Series(cens.astype(float)).rolling(window, min_periods=window).sum().to_numpy()
    end = int(np.nanargmax(np.where(np.isnan(roll), -1, roll))) if np.isfinite(roll).any() else len(cens) - 1
    sl = slice(max(end - window + 1, 0), end + 1)
    fig, axes = create_subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(sc.index[sl], sc.iloc[sl], color=PALETTE["blue_main"], label="GARCH kiểm duyệt")
    ax.plot(sp.index[sl], sp.iloc[sl], color=PALETTE["red_strong"], lw=1.5, label="GARCH thường")
    idx = sc.index[sl][cens[sl]]
    ax.plot(idx, np.full(len(idx), ax.get_ylim()[0]), "|", ms=14, mew=2, color=PALETTE["ink"], label="Phiên chạm biên")
    ax.set_ylabel(r"$\hat\sigma_t$ (%/ngày)")
    ax.set_xlabel("Ngày")
    ax.set_title(f"{v} — phân phối {DIST_VI[d]}, {window} phiên có nhiều phiên chạm biên nhất")
    ax.legend(loc="upper left")
    panel_label(ax, "a")
    ax = axes[1]
    ratios = [(bundle.sigma[bundle_key(best[u], "censored")][u] / bundle.sigma[bundle_key(best[u], "plain")][u]).to_numpy()
              for u in bundle.variables]
    ax.boxplot(ratios, orientation="horizontal", showfliers=False, patch_artist=True, tick_labels=bundle.variables,
               boxprops={"facecolor": PALETTE["blue_secondary"], "alpha": 0.6})
    ax.axvline(1.0, color=PALETTE["ink"], ls="--", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel(r"Tỷ số $\hat\sigma_t^{\mathrm{kiểm\ duyệt}}/\hat\sigma_t^{\mathrm{thường}}$")
    ax.set_ylabel("Mã cổ phiếu")
    panel_label(ax, "b")
    w.save_figure(fig, "C1h_bien_dong",
                  r"Biến động có điều kiện: (a) mã nhiều phiên chạm biên nhất, (b) tỷ số $\sigma_t$ kiểm duyệt / thường theo mã")
    return {"symbol": v, "dist": d}


@timed_step()
def stepC1_imputation(bundle: FilterBundle, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""Phần dư gán cho phiên chạm biên: $E[z \mid z \le a]$ (sàn) và $E[z \mid z \ge a]$ (trần) theo $a_t$ (C1i)."""
    w = _w(writer)
    lo, hi = bundle.limits
    fig, axes = create_subplots(1, 2, figsize=(12, 4.8))
    summary = []
    for ax, side, letter in zip(axes, ("lower", "upper"), "ab"):
        grid = np.linspace(-6.0, -0.2, 200) if side == "lower" else np.linspace(0.2, 6.0, 200)
        for d in bundle.dists:
            fits = bundle.fits[bundle_key(d, "censored")]
            shapes = [r.params["nu"] for r in fits.values() if d != "normal"]
            shape = float(np.median(shapes)) if shapes else None
            ax.plot(grid, truncated_moments(grid, d, shape, side)[0], color=DIST_COLORS[d], lw=2, label=f"{DIST_VI[d]} (lý thuyết)")
            pts_a, pts_z = [], []
            for v, r in fits.items():
                mask = (r.censored == (-1 if side == "lower" else 1)).to_numpy()
                if mask.any():
                    a = ((lo if side == "lower" else hi) - r.params["mu"]) / r.cond_vol.to_numpy()[mask]
                    pts_a.append(a)
                    pts_z.append(r.std_resid.to_numpy()[mask])
            if pts_a:
                a_all, z_all = np.concatenate(pts_a), np.concatenate(pts_z)
                ax.plot(a_all, z_all, ".", ms=5, color=DIST_COLORS[d], alpha=0.5)
                summary.append({"side": side, "dist": d, "n": a_all.size, "mean_a": float(a_all.mean()),
                                "mean_z_imputed": float(z_all.mean())})
        ax.plot(grid, grid, ":", color=PALETTE["ink"], lw=1, label=r"$z=a$")
        ax.set_xlabel(r"Ngưỡng chuẩn hoá $a_t=(c-\hat\mu)/\hat\sigma_t$")
        ax.set_ylabel(r"$E[z\mid z\leq a]$" if side == "lower" else r"$E[z\mid z\geq a]$")
        ax.set_title("Phiên chạm sàn" if side == "lower" else "Phiên chạm trần")
        panel_label(ax, letter)
    axes[0].legend(fontsize=9, loc="upper left")
    w.save_figure(fig, "C1i_phan_du_kiem_duyet",
                  r"Phần dư gán cho phiên chạm biên: đường lý thuyết (tham số hình dạng trung vị) và giá trị thực tế (chấm)")
    return {"summary": pd.DataFrame(summary)}
