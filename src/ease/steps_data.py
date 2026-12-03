r"""(E1) Chọn mã, dựng bộ dữ liệu và tham số hình dạng $\hat\xi$ GPD của đuôi trái."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, panel_label
from ..reporting import ReportWriter
from ..tail import gpd_table, intervals_overlap
from .common import DATASET_COLORS, DATASET_VI, MAIN_DATASET, SECTOR_VI, _w


# ===========================================================================
# (E1) Chọn mã và dựng dữ liệu
# ===========================================================================

def select_universe(processed: dict[str, pd.DataFrame], n_stocks: int = config.EASE_N_STOCKS,
                    start: pd.Timestamp = config.EASE_START,
                    max_missing: float = config.EASE_MAX_MISSING) -> pd.DataFrame:
    """Chọn ``n_stocks`` mã có giá trị giao dịch trung vị cao nhất trong số các mã có dữ liệu
    từ ``start`` và thiếu không quá ``max_missing`` số phiên (quy tắc khách quan, không chọn tay).

    Bản SQL tương đương: ``src.warehouse.ease_universe`` (kiểm tra trùng khớp trong test)."""
    daily = processed["returns_daily"].loc[start:]
    first = processed["returns_daily"].apply(lambda s: s.first_valid_index())
    missing = daily.isna().mean()
    eligible = missing.index[(first <= start + pd.Timedelta(days=7)) & (missing <= max_missing)]
    panel = processed["panel"]
    panel = panel[(panel["time"] >= start) & panel["symbol"].isin(eligible)]
    tv = (panel["close"] * panel["volume"]).groupby(panel["symbol"]).median().sort_values(ascending=False)
    top = tv.index[:n_stocks]
    return pd.DataFrame({"symbol": top, "sector": [SECTOR_VI.get(s, "Khác") for s in top],
                         "median_traded_value_bn": (tv.loc[top] / 1e6).to_numpy(),  # nghìn đồng × CP → tỷ đồng
                         "missing_share": missing.loc[top].to_numpy(),
                         "first_return": first.loc[top].dt.date.to_numpy()})


def build_datasets(processed: dict[str, pd.DataFrame], symbols: list[str],
                   start: pd.Timestamp = config.EASE_START) -> dict[str, pd.DataFrame]:
    r"""Bộ dữ liệu $n \times p$ không thiếu trên BIẾN GỐC (chỉ giữ ngày/tuần mọi mã đều có lợi suất)."""
    return {
        "daily_raw": processed["returns_daily"].loc[start:, symbols].dropna(),
        "weekly": processed["returns_weekly"].loc[start:, symbols].dropna(),
    }


def limit_masks(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Phiên chạm trần / sàn: log-return $\geq \ln(1+6.75\%)$ hoặc $\leq \ln(1-6.75\%)$.

    Chỉ dùng trong notebook đánh giá biên độ giá (05)."""
    return (returns >= np.log1p(config.NEAR_LIMIT_RETURN),
            returns <= np.log1p(-config.NEAR_LIMIT_RETURN))


def censoring_masks(processed: dict[str, pd.DataFrame],
                    datasets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame | None]:
    """Mặt nạ phiên chạm biên căn theo hàng của từng bộ dữ liệu ngày (tuần: None). Chỉ dùng trong notebook 05."""
    daily = processed["returns_daily"]
    out: dict[str, pd.DataFrame | None] = {}
    for name, df in datasets.items():
        if name.startswith("daily"):
            up, down = limit_masks(daily.loc[df.index, df.columns])
            out[name] = up | down
        else:
            out[name] = None
    return out


def lower_coexceedance(data: pd.DataFrame, q: float = 0.05) -> pd.Series:
    """Số mã đồng thời nằm trong đuôi trái (dưới phân vị ``q`` của chính mã đó) ở mỗi kỳ."""
    return (data <= data.quantile(q)).sum(axis=1)


@timed_step()
def stepE1_data(processed: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> dict[str, object]:
    w = _w(writer)
    universe = select_universe(processed)
    symbols = universe["symbol"].tolist()
    datasets = build_datasets(processed, symbols)
    overview = pd.DataFrame([{"dataset": name, "mo_ta": DATASET_VI[name], "n": len(df), "p": df.shape[1],
                              "k_default": int(np.floor(len(df) ** 0.4)),
                              "start": df.index.min().date(), "end": df.index.max().date()}
                             for name, df in datasets.items()])
    w.save_table(universe, "E1_universe", "Các mã dùng cho EASE (thanh khoản cao nhất, đủ dữ liệu)")
    w.save_table(overview, "E1_datasets", r"Các bộ dữ liệu đầu vào của EASE (biến gốc), $k = \lfloor n^{0.4} \rfloor$")

    fig, axes = create_subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    p = len(symbols)
    for name, df in datasets.items():
        cnt = lower_coexceedance(df).value_counts().reindex(range(p + 1), fill_value=0)
        ax.plot(cnt.index, cnt / cnt.sum(), "o-", ms=3.5, color=DATASET_COLORS[name], label=DATASET_VI[name])
    rng = np.random.default_rng(0)
    indep = np.bincount(rng.binomial(p, 0.05, 200_000), minlength=p + 1) / 200_000
    ax.plot(range(p + 1), indep, "--", color=PALETTE["neutral_dark"], label="Nếu các mã độc lập")
    ax.set_yscale("log")
    ax.set_xlabel(r"Số mã cùng ở đuôi trái ($X_j \leq$ phân vị 5% của mã)")
    ax.set_ylabel("Tỷ lệ số kỳ (thang log)")
    ax.set_title("Cực trị trái xuất hiện đồng thời")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    for name, df in datasets.items():
        z = (-(df - df.mean()) / df.std()).to_numpy().ravel()
        x = np.sort(z[z > 0])[::-1]
        surv = np.arange(1, x.size + 1) / z.size
        ax.loglog(x, surv, color=DATASET_COLORS[name], label=DATASET_VI[name], lw=1.4)
    ax.set_xlabel(r"$-x$ chuẩn hoá (đơn vị độ lệch chuẩn)")
    ax.set_ylabel(r"$P(-X > x)$")
    ax.set_title("Hàm sống sót của đuôi trái, gộp mọi mã (thang log–log)")
    ax.set_xlim(left=0.5)
    ax.legend()
    panel_label(ax, "b")
    w.save_figure(fig, "E1_data_overview", "Cực trị trái đồng thời giữa các mã và đuôi trái của các bộ dữ liệu gốc")
    return {"universe": universe, "datasets": datasets, "overview": overview}


@timed_step()
def stepE1_tail_shape(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                      quantile: float = 0.95) -> pd.DataFrame:
    r"""Mục 5.2 bài báo: $\hat\xi$ GPD ($\pm$ SE) của ĐUÔI TRÁI từng mã trên phần vượt phân vị 95%."""
    w = _w(writer)
    tables = [gpd_table(df, quantile).assign(dataset=name) for name, df in datasets.items()]
    res = pd.concat(tables, ignore_index=True)
    res = res[res["tail"] == "lower"].reset_index(drop=True)
    overlap = [{"dataset": ds,
                "khoang_2SE_giao_nhau": intervals_overlap(g.dropna(subset=["xi_se"])),
                "so_ma_xi_le_0.5_bi_loai": int((g["xi"] <= -0.5).sum()),
                "so_ma_dung_kiem_tra": int(g["xi_se"].notna().sum()),
                "ty_le_xi_duong_co_y_nghia": float(g["xi_significant"].mean()),
                "xi_trung_vi": float(g["xi"].median())}
               for ds, g in res.groupby("dataset")]
    w.save_table(res, "E1b_gpd_shape", rf"$\hat\xi$ GPD và SE của đuôi trái trên phần vượt phân vị {quantile:.0%} (biến gốc)")
    w.save_table(pd.DataFrame(overlap), "E1b_gpd_overlap",
                 r"Kiểm tra 'cùng chỉ số đuôi' theo bài báo: các khoảng $\hat\xi \pm 2$SE có giao nhau?")
    names = list(datasets[MAIN_DATASET].columns)
    fig, axes = create_subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.2), sharey=True)
    y = np.arange(len(names))
    for ax, ds, letter in zip(axes, datasets, "abc"):
        sub = res[res["dataset"] == ds].set_index("variable").loc[names]
        ax.errorbar(sub["xi"], y, xerr=2 * sub["xi_se"], fmt="s", ms=4, color=PALETTE["red_strong"], capsize=2,
                    lw=1, label="Đuôi trái")
        ax.axvline(0, color=PALETTE["ink"], lw=1)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlabel(r"$\hat\xi$ GPD $\pm$ 2SE ($\xi > 0$: đuôi nặng, $\alpha = 1/\xi$)")
        ax.set_title(DATASET_VI[ds])
        panel_label(ax, letter)
    w.save_figure(fig, "E1b_gpd_shape", r"Tham số hình dạng $\hat\xi$ GPD của đuôi trái theo mã (Mục 5.2 bài báo)")
    return res
