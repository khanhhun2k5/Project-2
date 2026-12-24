"""Vẽ các hình của báo cáo bằng hàm vẽ trong src/, cỡ chữ hợp khổ A4. Chạy từ đâu cũng được: python ve_hinh.py

Hình từ dữ liệu HOSE được tính lại từ bộ đệm giá. Ba hình mô phỏng dùng các bảng kết quả đã in
trong notebook 04 và 11 (chạy lại mô phỏng mất nhiều thời gian).
"""
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src import assumptions as check, figures as fg, local_checks as local, summary_figures as sf
from src.diagnostics import LIMIT, block_bootstrap, detect_limits
from src.five_dim import five_series
from src.local_study import scores_of
from src.local_tail import DEFAULT_CAP, local_coefficients
from src.market_data import BAND_START, UNIVERSE, download_prices, panel
from src.scm import clip_with_carry

fg.apply_style()
STOCKS = ["BVH", "PVD", "GMD", "KBC"]
NAMES = ["Λ", "Θ", "EASE", "DirectLiNGAM", "VAR-LiNGAM"]


def save(fig, name, size):
    fig.set_size_inches(*size)
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight")


# ---------------------------------------------------------------- Mô phỏng
latent = np.zeros((8, 2)); latent[1] = [15.0, 0.4 * 15.0]
quiet = np.random.default_rng(5).standard_t(2.5, (8, 2)) * 0.25
quiet[1] = 0
path = latent + quiet
save(fg.single_shock(path, clip_with_carry(path, 4.0), 4.0, "Quá trình dồn một cú sốc qua nhiều phiên"), "mot_cu_soc", (9.5, 4.2))

table = pd.DataFrame(  # notebook 04, mục 3
    {500: [.840, .030, .225, .700], 1000: [.895, 0, .165, .740], 2000: [.885, 0, .120, .760],
     3473: [.955, .010, .040, .850], 10_000: [.980, .400, .020, .980], 40_000: [.975, .525, 0, 1]},
    index=["không", "tĩnh", "dồn", "lọc"])
save(fg.recovery(table, {"không": ("không biên độ", fg.NAVY), "lọc": ("đã lọc", fg.SKY),
                         "tĩnh": ("công thức gốc", fg.GRAY), "dồn": ("dồn cú sốc", fg.ALERT)},
                 "Tỷ lệ EASE tìm đúng thứ tự theo cỡ mẫu", 3473), "phan_vi_du", (9.2, 4.6))

curve = pd.DataFrame([[.040, .036, .065, .019, .028], [.026, .025, .063, .120, .096], [.015, .018, .076, .297, .250],
                      [.033, .017, .079, .656, .506], [.152, .020, .094, .802, .679]],
                     index=[.033, .060, .103, .180, .267], columns=NAMES)  # notebook 11, mục 5.2
save(sf.method_curves(curve, "Tỷ lệ phiên chạm biên của các mã", "Tỷ lệ cặp xếp ngược",
                      "Tỷ lệ cặp xếp ngược theo tần suất chạm biên"), "loi_theo_cham_bien", (9.2, 4.6))
sizes = pd.DataFrame([[.090, .085, .117, .116, .105], [.060, .059, .076, .116, .107], [.030, .035, .059, .111, .099]],
                     index=[1000, 1700, 3425], columns=NAMES)
save(sf.method_curves(sizes, "Số phiên n (thang log)", "Tỷ lệ cặp xếp ngược", "Tỷ lệ cặp xếp ngược theo cỡ mẫu", sizes=True),
     "loi_theo_co_mau", (9.2, 4.6))

# ---------------------------------------------------------------- HOSE
prices = download_prices([*UNIVERSE, "VNINDEX"], BAND_START, date(2026, 12, 22))
index_close = prices.pop("VNINDEX")["close"]
close, high, low = (panel(prices, field) for field in ("close", "high", "low"))
returns = detect_limits(close, high, low)
vnindex = index_close.reindex(close.index).pct_change(fill_method=None).iloc[1:]
everyone = five_series(returns.raw, returns.censored, vnindex, list(returns.raw), LIMIT)
data = five_series(returns.raw, returns.censored, vnindex, STOCKS, LIMIT)
n, m = len(data.y), data.market

save(sf.return_histograms(data.y, data.limits, data.names, "Phân phối lợi suất ngày của năm chuỗi"), "phan_phoi_loi_suat", (10.5, 3.9))

hit = np.abs(data.y) >= data.limits * (1 - 1e-9)
following = {}
for j, name in enumerate(STOCKS):
    signed = 100 * np.sign(data.y[:-1, j]) * data.y[1:, j]
    following[name] = (signed[hit[:-1, j]], signed[~hit[:-1, j]])
save(sf.compared_histograms(following, ("sau phiên chạm biên", "sau phiên khác"), (fg.ALERT, fg.NAVY), np.arange(-7.5, 7.6, 1.0),
                            "Lợi suất phiên sau, tính theo chiều của phiên trước (%)", "Lợi suất của phiên kế tiếp"), "phien_ke_tiep", (10.5, 4.2))

slope = check.slopes(data, block_bootstrap(n, 400, 20, np.random.default_rng(2)), within_band=True)
save(sf.slopes_by_group(slope, "Độ nhạy của các mã với VN-Index theo nhóm phiên"), "do_nhay", (8.8, 4.4))

scores = scores_of(data)
value = local_coefficients(scores)
indices = block_bootstrap(n, 1000, 20, np.random.default_rng(1))
sample = np.concatenate([local_coefficients(scores, part) for part in np.array_split(indices, 20)])
lower, upper = np.quantile(sample, [0.05, 0.95], axis=0)
cells = {(name, label): {"Λ": value[c], "dưới": lower[c], "trên": upper[c]} for k, name in enumerate(STOCKS)
         for label, c in (("VN-Index → mã", (m, k)), ("mã → VN-Index", (k, m)))}
save(sf.two_way(pd.DataFrame(cells).T, 1 - DEFAULT_CAP / 2, "Hệ số Λ hai chiều giữa VN-Index và các mã"), "lambda_hai_chieu", (8.8, 4.4))

band = local.band_experiment(data, np.arange(0.07, 0.0249, -0.005))
save(sf.band_deviation(band, "Ảnh hưởng của biên độ hẹp dần lên hai hệ số"), "bo_hep_bien_do", (9.8, 4.2))
pull = local.index_pull(everyone)
figure = sf.index_pull(pull, pull.attrs["ngưỡng"], "Sức kéo lên VN-Index và chênh lệch hai chiều")
figure.axes[0].set_ylim(bottom=-0.04)
save(figure, "suc_keo_chi_so", (8.8, 5.2))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(n, data.names)
    print(pd.DataFrame(value, data.names, data.names).round(3).to_string())
    print(pd.DataFrame(cells).T.round(3).to_string())
    print(band.round(3).to_string())
    print((pull["chênh lệch"] > 0).sum(), pull.sort_values("đẩy tối đa", ascending=False).head(3).round(3).to_string())
    print(slope.round(3).to_string())
