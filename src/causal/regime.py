r"""Chế độ thị trường cho EASE: gán nhãn (Markov-switching, sự kiện, ngưỡng RV), lấy mẫu theo đoạn, so sánh hai chế độ.

Lõi thuần (numpy/pandas/scipy/statsmodels, KHÔNG matplotlib) để cả ``src.ease`` lẫn ``src.cgease`` dùng lại.
Chỉ dùng hệ số đuôi nhân quả bên trái $\Gamma^L$; hai chế độ luôn cùng $n$ và cùng $k = \lfloor n^{0.4} \rfloor$.

Khái niệm:

* **Nhãn** (``RegimeLabels.labels``): Series theo ngày, giá trị thuộc ``STATES`` hoặc NaN (phiên bị bỏ).
* **Đoạn** (spell): dãy phiên LIÊN TIẾP (trong lịch của nhãn) cùng một nhãn; NaN cắt đoạn. Mọi phép lấy mẫu khối
  đều nằm trọn trong một đoạn nên không có khối nào vắt qua ranh giới hai chế độ.
* **So sánh** (``compare_regimes``): Kendall $\tau$ giữa hai thứ tự EASE (kiểm định hoán vị nhãn theo khối) và
  $\Delta\Gamma^L_{ij} = \Gamma^L_{ij}(B) - \Gamma^L_{ij}(A)$ theo từng cạnh
  (bootstrap khối trong đoạn + Benjamini-Hochberg).

Hạn chế đã biết: VNINDEX chứa chính 12 mã đang phân tích nên nhãn chế độ dựa trên VNINDEX có thể lệch chọn mẫu
(chọn theo biến cố cực trị của chính các mã). Giảm thiểu: Markov-switching mặc định chỉ đổi PHƯƠNG SAI, ngưỡng RV
dùng giá trị TRỄ; kết luận nên dựa trên nhất quán giữa các cách gán nhãn.
"""
from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .. import config
from .ease import causal_tail_matrix, default_k, ease_order_from_matrix, order_agreement, precedence_matrix

STATES: tuple[str, str] = ("binh_on", "cang_thang")
SPELL_COLUMNS = ("spell_id", "regime", "start", "end", "i0", "i1", "n")      # [i0, i1): vị trí trong chỉ số nhãn
METHODS = ("markov", "events", "rv")
MS_MIN_OBS = 100


# ---------------------------------------------------------------------------
# Nhãn và đoạn
# ---------------------------------------------------------------------------

def _check_index(index: pd.Index, name: str = "chỉ số") -> None:
    if not isinstance(index, pd.DatetimeIndex) or not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError(f"{name} phải là DatetimeIndex tăng dần và duy nhất")


def _empty_spells() -> pd.DataFrame:
    return pd.DataFrame({"spell_id": pd.Series(dtype=int), "regime": pd.Series(dtype=object),
                         "start": pd.Series(dtype="datetime64[ns]"), "end": pd.Series(dtype="datetime64[ns]"),
                         "i0": pd.Series(dtype=int), "i1": pd.Series(dtype=int), "n": pd.Series(dtype=int)})


def spells_from_labels(labels: pd.Series) -> pd.DataFrame:
    r"""Bảng các đoạn liên tục (cột ``SPELL_COLUMNS``) từ chuỗi nhãn.

    Đoạn = dãy vị trí liên tiếp trong CHỈ SỐ của ``labels`` có cùng nhãn khác NaN; NaN cắt đoạn.
    ``[i0, i1)`` là vị trí (nửa mở), ``n = i1 - i0``. Chuỗi rỗng hoặc toàn NaN cho bảng rỗng đúng cột.
    Lỗi: chỉ số không phải DatetimeIndex tăng dần duy nhất; nhãn ngoài ``STATES``.
    """
    if len(labels) == 0:
        return _empty_spells()
    _check_index(labels.index, "chỉ số của nhãn")
    values = labels.to_numpy(dtype=object)
    missing = pd.isna(values)
    bad = {v for v in values[~missing] if v not in STATES}
    if bad:
        raise ValueError(f"nhãn chế độ phải thuộc {STATES}, gặp {sorted(map(str, bad))}")
    rows: list[dict[str, object]] = []
    start = 0
    for t in range(1, len(values) + 1):
        if t == len(values) or missing[t] != missing[start] or (not missing[start] and values[t] != values[start]):
            if not missing[start]:
                rows.append({"regime": values[start], "start": labels.index[start], "end": labels.index[t - 1],
                             "i0": start, "i1": t, "n": t - start})
            start = t
    if not rows:
        return _empty_spells()
    out = pd.DataFrame(rows)
    out.insert(0, "spell_id", np.arange(len(out)))
    return out[list(SPELL_COLUMNS)]


def drop_short_spells(labels: pd.Series, min_len: int) -> pd.Series:
    """Đặt NaN cho các đoạn ngắn hơn ``min_len`` phiên (``min_len = 1``: không làm gì)."""
    if min_len < 1:
        raise ValueError("min_len phải >= 1")
    out = labels.copy()
    if min_len == 1:
        return out
    spells = spells_from_labels(labels)
    for i0, i1 in spells.loc[spells["n"] < min_len, ["i0", "i1"]].itertuples(index=False):
        out.iloc[i0:i1] = np.nan
    return out


@dataclass(frozen=True)
class RegimeLabels:
    r"""Nhãn chế độ thống nhất cho ba cách gán nhãn.

    Attributes:
        labels: Series (DatetimeIndex tăng dần, duy nhất), giá trị thuộc ``STATES`` hoặc NaN; dtype object.
        spells: bảng đoạn (``SPELL_COLUMNS``), sắp theo ``i0``.
        method: ``"markov"``, ``"events"`` hoặc ``"rv"``.
        score: Markov: xác suất chế độ căng thẳng; RV: RV trễ; sự kiện: None.
        meta: tham số, phương sai từng trạng thái, ma trận chuyển, hội tụ...
    """

    labels: pd.Series
    spells: pd.DataFrame
    method: str
    score: pd.Series | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def positions(self, regime: str) -> np.ndarray:
        """Vị trí (int) các phiên thuộc ``regime`` trong chỉ số nhãn."""
        return np.flatnonzero(self.labels.to_numpy(dtype=object) == regime)

    def sizes(self) -> pd.DataFrame:
        """Theo chế độ: ``n_phien``, ``n_doan``, ``doan_dai_nhat``, ``doan_trung_vi``."""
        rows = []
        for state in STATES:
            lengths = self.spells.loc[self.spells["regime"] == state, "n"]
            rows.append({"che_do": state, "n_phien": int(lengths.sum()), "n_doan": int(len(lengths)),
                         "doan_dai_nhat": int(lengths.max()) if len(lengths) else 0,
                         "doan_trung_vi": float(lengths.median()) if len(lengths) else float("nan")})
        return pd.DataFrame(rows)


def _make(labels: pd.Series, method: str, score: pd.Series | None, meta: dict[str, object],
          min_spell: int = 1) -> RegimeLabels:
    labels = drop_short_spells(labels, min_spell)
    meta = {**meta, "min_spell": min_spell}
    return RegimeLabels(labels, spells_from_labels(labels), method, score, meta)


def align_labels(reg: RegimeLabels, index: pd.DatetimeIndex) -> RegimeLabels:
    """Đưa nhãn về lịch của panel (``index``); ngày thiếu nhãn thành NaN và TÍNH LẠI đoạn theo vị trí trong ``index``.

    "Liên tục" nghĩa là liên tiếp trong ``index`` (lịch phân tích), không theo ngày lịch.
    """
    _check_index(index, "index")
    labels = reg.labels.reindex(index)
    labels = pd.Series(labels.to_numpy(dtype=object), index=index, name=reg.labels.name)
    score = None if reg.score is None else reg.score.reindex(index)
    return replace(reg, labels=labels, spells=spells_from_labels(labels), score=score)


# ---------------------------------------------------------------------------
# Gán nhãn: sự kiện, ngưỡng RV, Markov-switching
# ---------------------------------------------------------------------------

def event_regimes(index: pd.DatetimeIndex, events: Mapping[str, Sequence[tuple[str, str]]], *,
                  other: str | None = None) -> RegimeLabels:
    """Nhãn theo khoảng sự kiện ``{"cang_thang": [(đầu, cuối), ...], "binh_on": [...]}``; hai đầu đều gồm.

    ``other``: nhãn cho phiên không thuộc khoảng nào (None: NaN). Khoảng nằm ngoài ``index`` một phần bị cắt
    (ghi ``meta["cat_bien"]``). Lỗi: khoá ngoài ``STATES``; đầu > cuối; khoảng của HAI chế độ chồng nhau;
    không khoảng nào trùng ``index``.
    """
    _check_index(index, "index")
    if other is not None and other not in STATES:
        raise ValueError(f"other phải là None hoặc thuộc {STATES}")
    spans: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for regime, intervals in events.items():
        if regime not in STATES:
            raise ValueError(f"khoá sự kiện phải thuộc {STATES}, gặp {regime!r}")
        spans[regime] = []
        for a, b in intervals:
            lo, hi = pd.Timestamp(a), pd.Timestamp(b)
            if lo > hi:
                raise ValueError(f"khoảng sự kiện có ngày đầu sau ngày cuối: ({a}, {b})")
            spans[regime].append((lo, hi))
    flat = [(r, lo, hi) for r, items in spans.items() for lo, hi in items]
    for i, (r1, lo1, hi1) in enumerate(flat):
        for r2, lo2, hi2 in flat[i + 1:]:
            if r1 != r2 and lo1 <= hi2 and lo2 <= hi1:
                raise ValueError(f"khoảng của hai chế độ chồng nhau: {r1} ({lo1.date()}..{hi1.date()}) "
                                 f"và {r2} ({lo2.date()}..{hi2.date()})")
    labels = np.full(len(index), np.nan if other is None else other, dtype=object)
    cut, hit = [], False
    for regime, lo, hi in flat:
        mask = (index >= lo) & (index <= hi)
        hit |= bool(mask.any())
        labels[mask] = regime
        if len(index) and (lo < index[0] or hi > index[-1]):
            cut.append((regime, str(lo.date()), str(hi.date())))
    if not hit:
        raise ValueError("không khoảng sự kiện nào trùng với chỉ số ngày")
    series = pd.Series(labels, index=index, name="regime")
    return _make(series, "events", None, {"events": {r: [(str(a.date()), str(b.date())) for a, b in v]
                                                      for r, v in spans.items()},
                                           "other": other, "cat_bien": cut})


def rv_regimes(returns: pd.Series, *, window: int = 21, q: float = 0.75, lag: int = 1,
               threshold_mode: str = "full", min_spell: int = 1) -> RegimeLabels:
    r"""Nhãn theo biến động thực hiện: $RV_t = \sqrt{\sum_{s=t-w+1}^{t} r_s^2}$, $s_t = RV_{t-\text{lag}}$.

    Ngưỡng $c$ = phân vị ``q`` của $s$. ``threshold_mode="full"``: toàn mẫu (nhìn trước ở NGƯỠNG, mặc định tạm);
    ``"expanding"``: $c_t$ = phân vị của $s_{1..t}$ với ``min_periods = 2 * window``
    (không nhìn trước, mất vài tháng đầu).
    $s_t > c$ là ``cang_thang``, $s_t \le c$ là ``binh_on``, $s_t$ thiếu thì NaN.
    ``lag = 0`` bị CẤM vì chế độ sẽ được định nghĩa bằng chính dữ liệu đang đo. ``min_spell > 1`` loại đoạn ngắn
    (dùng độ dài đoạn nên nhìn trước nhẹ).
    """
    if window < 2:
        raise ValueError("window phải >= 2")
    if lag < 1:
        raise ValueError("lag phải >= 1 (lag = 0 làm chế độ phụ thuộc chính dữ liệu đang đo)")
    if not 0 < q < 1:
        raise ValueError("q phải thuộc (0, 1)")
    if threshold_mode not in ("full", "expanding"):
        raise ValueError("threshold_mode phải là 'full' hoặc 'expanding'")
    _check_index(returns.index, "chỉ số của returns")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns chứa NaN/inf")
    rv = np.sqrt((returns.astype(float) ** 2).rolling(window, min_periods=window).sum())
    score = rv.shift(lag).rename("rv_tre")
    if threshold_mode == "full":
        cut: pd.Series | float = float(np.nanquantile(score.to_numpy(), q))
    else:
        cut = score.expanding(min_periods=2 * window).quantile(q)
    threshold = pd.Series(cut, index=score.index)              # hằng số (full) hoặc theo thời gian (expanding)
    labels = np.where(score > threshold, STATES[1], STATES[0]).astype(object)
    labels[(score.isna() | threshold.isna()).to_numpy()] = np.nan
    series = pd.Series(labels, index=returns.index, name="regime")
    meta: dict[str, object] = {"window": window, "q": q, "lag": lag, "threshold_mode": threshold_mode}
    if threshold_mode == "full":
        meta["threshold"] = cut
    return _make(series, "rv", score, meta, min_spell)


def _fit_markov(values: np.ndarray, switching_mean: bool, search_reps: int, seed: int):
    """Khớp ``MarkovRegression``; ``rng=seed`` (statsmodels >= 0.15) để tái lập, không động tới RNG toàn cục."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    model = MarkovRegression(values, k_regimes=2, trend="c", switching_trend=switching_mean,
                             switching_variance=True)
    kwargs: dict[str, object] = {"search_reps": search_reps, "disp": False}
    if "rng" in inspect.signature(model.fit).parameters:
        kwargs["rng"] = seed
        return model, model.fit(**kwargs)
    state = np.random.get_state()                    # phiên bản cũ: dùng RNG toàn cục => lưu/khôi phục
    try:
        np.random.seed(seed % (2 ** 32))
        return model, model.fit(**kwargs)
    finally:
        np.random.set_state(state)


def markov_regimes(returns: pd.Series, *, threshold: float = 0.8, prob: str = "smoothed",
                   switching_mean: bool = False, scale: float = 100.0, search_reps: int = 20,
                   seed: int = 0, min_spell: int = 1) -> RegimeLabels:
    r"""Markov-switching hai trạng thái, chuyển theo PHƯƠNG SAI (``MarkovRegression``, hằng số chung mặc định).

    Trạng thái căng thẳng = trạng thái có $\sigma^2$ lớn hơn (không tin thứ tự 0/1 của statsmodels). Với $p_t$ là
    xác suất căng thẳng: $p_t > $ ``threshold`` là ``cang_thang``; $p_t < 1 - $ ``threshold`` là ``binh_on``;
    còn lại NaN (mơ hồ). ``prob="smoothed"`` dùng cả mẫu (nhìn trước); ``"filtered"`` chỉ dùng thông tin tới $t$.
    ``returns`` nhân ``scale`` trước khi khớp (ổn định số). Không hội tụ: ``warnings.warn`` và
    ``meta["converged"] = False`` (không raise).
    """
    if not 0.5 < threshold < 1:
        raise ValueError("threshold phải thuộc (0.5, 1)")
    if prob not in ("smoothed", "filtered"):
        raise ValueError("prob phải là 'smoothed' hoặc 'filtered'")
    _check_index(returns.index, "chỉ số của returns")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("returns chứa NaN/inf")
    if len(values) < MS_MIN_OBS:
        raise ValueError(f"cần ít nhất {MS_MIN_OBS} quan sát để khớp Markov-switching")
    model, res = _fit_markov(values * scale, switching_mean, search_reps, seed)
    names = list(model.param_names)
    params = np.asarray(res.params, dtype=float)
    sigma_idx = [i for i, name in enumerate(names) if name.startswith("sigma2")]
    sigma2 = params[sigma_idx] / scale ** 2
    stress = int(np.argmax(sigma2))
    converged = bool(res.mle_retvals.get("converged", True)) if isinstance(res.mle_retvals, dict) else True
    if not converged:
        warnings.warn("Markov-switching không hội tụ; nhãn chế độ có thể không đáng tin", RuntimeWarning, stacklevel=2)
    table = res.smoothed_marginal_probabilities if prob == "smoothed" else res.filtered_marginal_probabilities
    p_stress = pd.Series(np.clip(np.asarray(table, dtype=float)[:, stress], 0.0, 1.0), index=returns.index,
                         name="p_cang_thang")
    labels = np.full(len(p_stress), np.nan, dtype=object)
    labels[(p_stress > threshold).to_numpy()] = STATES[1]
    labels[(p_stress < 1 - threshold).to_numpy()] = STATES[0]
    series = pd.Series(labels, index=returns.index, name="regime")
    trans = np.asarray(res.regime_transition, dtype=float)[:, :, 0]
    meta: dict[str, object] = {
        "threshold": threshold, "prob": prob, "switching_mean": switching_mean, "scale": scale, "seed": seed,
        "param_names": names, "n_params": len(names), "sigma2": {"binh_on": float(sigma2.min()),
                                                                  "cang_thang": float(sigma2.max())},
        "stress_state": stress, "transition": trans, "llf": float(res.llf), "converged": converged,
        "ty_le_cang_thang": float(np.mean(p_stress.to_numpy() > 0.5))}
    return _make(series, "markov", p_stress, meta, min_spell)


# ---------------------------------------------------------------------------
# Lấy mẫu theo đoạn (lõi numpy: tính trước khối/ứng viên một lần cho nhiều lần rút)
# ---------------------------------------------------------------------------

def _check_spells(spells: pd.DataFrame) -> None:
    if len(spells) == 0:
        raise ValueError("không có đoạn nào để lấy mẫu")


def _bounds(spells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    _check_spells(spells)
    return spells["i0"].to_numpy(dtype=int), spells["i1"].to_numpy(dtype=int)


def _chop(i0: np.ndarray, i1: np.ndarray, block_size: int) -> list[np.ndarray]:
    """Chia mỗi đoạn thành khối liên tiếp KHÔNG chồng độ dài ``block_size`` (khối cuối của đoạn có thể ngắn hơn)."""
    return [np.arange(s, min(s + block_size, b)) for a, b in zip(i0, i1, strict=True) for s in range(a, b, block_size)]


def _shuffled(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def _candidates(i0: np.ndarray, i1: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Ứng viên khối của bootstrap: (vị trí bắt đầu, độ dài, trọng số) với mọi khối nằm trọn trong một đoạn.

    Trọng số mỗi ứng viên của đoạn dài $m$ (có $c$ ứng viên, độ dài khối $L_s = \min(L, m)$) là $m / (c L_s)$: đoạn được
    chọn với xác suất tỉ lệ $m / L_s$ và mỗi lần chọn góp $L_s$ phiên, nên KỲ VỌNG tỉ lệ phiên của mỗi đoạn tỉ lệ độ dài
    đoạn (đoạn ngắn không bị phủ thiếu); bên trong đoạn thì đều."""
    starts, lens, weights = [], [], []
    for a, b in zip(i0, i1, strict=True):
        block = min(block_size, b - a)
        count = b - a - block + 1
        starts.append(np.arange(a, b - block + 1))
        lens.append(np.full(count, block))
        weights.append(np.full(count, (b - a) / (count * block)))
    return np.concatenate(starts), np.concatenate(lens), np.concatenate(weights)


def _draw_blocks(starts: np.ndarray, lens: np.ndarray, weights: np.ndarray, n: int, rng: np.random.Generator
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Rút ứng viên có hoàn lại tới khi đủ ``n`` phiên; trả (vị trí, mã khối) đã cắt còn ``n``.

    Mọi ứng viên cùng độ dài (mọi đoạn >= block_size): rút ĐỀU bằng ``rng.integers`` (bootstrap khối liên tiếp chuẩn,
    trùng ``moving_block_indices`` khi chỉ có một đoạn). Có đoạn ngắn hơn block_size: rút theo ``weights``."""
    uniform = bool((lens == lens[0]).all())
    prob = None if uniform else weights / weights.sum()
    picks: list[np.ndarray] = []
    total = 0
    while total < n:
        need = n - total
        size = -(-need // int(lens[0])) if uniform else max(1, int(np.ceil(need / lens.mean())))
        pick = rng.integers(0, len(starts), size=size) if uniform else rng.choice(len(starts), size=size, p=prob)
        picks.append(pick)
        total += int(lens[pick].sum())
    pick = np.concatenate(picks)
    length = lens[pick]
    offset = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)
    return (np.repeat(starts[pick], length) + offset)[:n], np.repeat(np.arange(len(pick)), length)[:n]


def _split_draws(positions: np.ndarray, block_ids: np.ndarray) -> list[np.ndarray]:
    """Tách chuỗi vị trí của một mẫu bootstrap thành các khối (theo mã khối)."""
    return np.split(positions, np.flatnonzero(np.diff(block_ids)) + 1)


def _cut_blocks(blocks: list[np.ndarray], lengths: np.ndarray, total_a: int
                ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Cắt dãy khối đã trộn thành phần A* (đúng ``total_a`` phiên đầu) và B* (phần còn lại); khối ở chỗ cắt chia đôi."""
    cum = np.cumsum(lengths)
    idx = int(np.searchsorted(cum, total_a, side="left"))
    take = total_a - (int(cum[idx - 1]) if idx else 0)
    rest = [blocks[idx][take:]] if take < len(blocks[idx]) else []
    return blocks[:idx] + [blocks[idx][:take]], rest + blocks[idx + 1:]


def _mean_gamma(arr: np.ndarray, blocks: list[np.ndarray], total: int, n: int, k: int, reps: int,
                rng: np.random.Generator) -> np.ndarray:
    r"""Trung bình $\Gamma^L$ trên ``reps`` mẫu con $n$ phiên (không hoàn lại, theo khối) từ ``blocks``;
    nếu ``total == n`` thì dùng toàn bộ (không rút, không gọi ``rng``)."""
    if total == n:
        return causal_tail_matrix(arr[np.sort(np.concatenate(blocks))], k)
    acc = 0.0
    for _ in range(reps):
        acc = acc + causal_tail_matrix(arr[np.sort(_shuffled(blocks, rng)[:n])], k)
    return acc / reps


def _subsample_stats(arr: np.ndarray, blocks: list[np.ndarray], total: int, n: int, k: int, reps: int,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    r"""``reps`` mẫu con $n$ phiên từ ``blocks`` -> ($\Gamma^L$ dạng (reps, p, p), thứ tự EASE dạng (reps, p)).
    ``total == n``: một mẫu cố định (không rút, không gọi ``rng``), trả với số mẫu = 1."""
    if total == n:
        rows = [np.sort(np.concatenate(blocks))]
    else:
        rows = [np.sort(_shuffled(blocks, rng)[:n]) for _ in range(reps)]
    pairs = [_gamma_and_order(arr, r, k) for r in rows]
    return np.stack([g for g, _ in pairs]), np.stack([o for _, o in pairs])


def _split_pooled(blocks: list[np.ndarray], n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    seq = _shuffled(blocks, rng)
    return np.sort(seq[:n]), np.sort(seq[n:2 * n])


def block_subsample(spells: pd.DataFrame, n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Mẫu con $n$ phiên KHÔNG hoàn lại: chia đoạn thành khối không chồng, trộn khối, lấy tới đủ $n$ (cắt khối cuối).

    Trả vị trí đã SẮP XẾP, không trùng. ``n`` bằng tổng độ dài: trả mọi vị trí (không gọi ``rng``).
    """
    i0, i1 = _bounds(spells)
    if n < 1 or block_size < 1:
        raise ValueError("n và block_size phải >= 1")
    total = int((i1 - i0).sum())
    if n > total:
        raise ValueError(f"n={n} lớn hơn tổng độ dài các đoạn ({total})")
    if n == total:
        return np.sort(np.concatenate([np.arange(a, b) for a, b in zip(i0, i1, strict=True)]))
    return np.sort(_shuffled(_chop(i0, i1, block_size), rng)[:n])


def spell_block_bootstrap(spells: pd.DataFrame, n: int, block_size: int, rng: np.random.Generator, *,
                          return_blocks: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    r"""Bootstrap khối liên tiếp CÓ hoàn lại, mỗi khối nằm trọn trong MỘT đoạn.

    Với đoạn dài $m$, độ dài khối $L = \min(\text{block\_size}, m)$ và các vị trí bắt đầu hợp lệ là $m - L + 1$ vị trí.
    Ứng viên = mọi (đoạn, vị trí bắt đầu). Khi mọi ứng viên cùng $L$ (mọi đoạn >= ``block_size``): rút ĐỀU một lần
    ``rng.integers(0, n_ung_vien, size=ceil(n/L))``, nên với MỘT đoạn $[0, n)$ kết quả trùng
    ``moving_block_indices``.
    Khi có đoạn ngắn hơn ``block_size``: rút lặp theo trọng số sao cho kỳ vọng tỉ lệ phiên của mỗi đoạn tỉ lệ
    độ dài đoạn (xác suất chọn đoạn tỉ lệ $m / \min(L, m)$, bên trong đoạn đều; rút đều sẽ phủ đoạn ngắn thiếu);
    rút tới đủ $n$ phiên rồi cắt còn $n$. ``return_blocks=True`` trả thêm mã khối của từng vị trí.
    """
    i0, i1 = _bounds(spells)
    if n < 1 or block_size < 1:
        raise ValueError("n và block_size phải >= 1")
    positions, blocks = _draw_blocks(*_candidates(i0, i1, block_size), n, rng)
    return (positions, blocks) if return_blocks else positions


def permutation_split(spells_a: pd.DataFrame, spells_b: pd.DataFrame, n: int, block_size: int,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Null hoán vị nhãn theo khối: gộp khối không chồng của hai chế độ, trộn, A* lấy $n$ phiên đầu, B* lấy $n$ tiếp.

    A* và B* rời nhau (khối nằm ở chỗ cắt có thể chia cho cả hai). Lỗi: tổng hai chế độ nhỏ hơn $2n$.
    """
    a0, a1 = _bounds(spells_a)
    b0, b1 = _bounds(spells_b)
    if n < 1 or block_size < 1:
        raise ValueError("n và block_size phải >= 1")
    total = int((a1 - a0).sum() + (b1 - b0).sum())
    if total < 2 * n:
        raise ValueError(f"tổng độ dài hai chế độ ({total}) nhỏ hơn 2n = {2 * n}")
    return _split_pooled(_chop(a0, a1, block_size) + _chop(b0, b1, block_size), n, rng)


# ---------------------------------------------------------------------------
# Hiệu chỉnh đa kiểm định
# ---------------------------------------------------------------------------

def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg: trả ``(reject, qvalues)``; NaN giữ nguyên vị trí (reject False, q NaN), m = số p khác NaN."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        order = np.argsort(pv, kind="stable")
        scaled = pv[order] * m / np.arange(1, m + 1)
        adjusted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
        q[np.flatnonzero(ok)[order]] = adjusted
    reject = np.zeros(p.shape, dtype=bool)
    reject[ok] = q[ok] <= alpha                    # tương đương quy tắc p_(i) <= i * alpha / m (như multipletests)
    return reject, q


# ---------------------------------------------------------------------------
# So sánh hai chế độ
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegimeComparison:
    r"""Kết quả ``compare_regimes`` (hiệu = B trừ A).

    Attributes:
        regimes: (A, B). series: tên chuỗi ("X" hoặc "Z"...). n, k, block_size: cỡ mẫu, ngưỡng đuôi, độ dài khối.
        tau: bảng theo mẫu con (``r``, ``tau``, ``p_r``). tau_summary: ``tau_mean``, ``tau_median``, ``p_tau``,
            ``n_perm``, ``n_sub``, ``n_sub_tau``, ``tau_stat``. tau_null: $T^*$ của các lần hoán vị.
        gamma: chế độ -> $\Gamma^L$ trung bình trên các mẫu con. delta: bảng từng cạnh. orders, precedence: thứ tự EASE
            và tỷ lệ "i đứng trước j" theo chế độ.
    """

    regimes: tuple[str, str]
    series: str
    n: int
    k: int
    block_size: int
    tau: pd.DataFrame
    tau_summary: dict[str, float]
    tau_null: np.ndarray
    gamma: dict[str, pd.DataFrame]
    delta: pd.DataFrame
    orders: dict[str, np.ndarray]
    precedence: dict[str, pd.DataFrame]
    meta: dict[str, object]


DELTA_TESTS = ("permutation", "bootstrap")
DEFAULT_N_SUB_DELTA = 5       # số mẫu con lấy trung bình cho Delta-hat (mặc định tạm; giữ chi phí thấp)
DEFAULT_N_SUB_TAU = 5         # số mẫu con lấy trung bình cho thống kê T của kiểm định tau (mặc định tạm)
TAU_EPS = 1e-12               # dung sai so sánh T* <= T (trung bình các tau hữu tỉ; tránh lệch làm tròn)


def _gamma_and_order(arr: np.ndarray, rows: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    matrix = causal_tail_matrix(arr[rows], k)
    return matrix, ease_order_from_matrix(matrix)[0]


def compare_regimes(data: pd.DataFrame, reg: RegimeLabels, regimes: tuple[str, str] = STATES, *,
                    series: str = "X", n: int | None = None, k: int | None = None, n_sub: int = 200,
                    block_size: int = 10, n_boot: int = 500, n_perm: int = 500,
                    edges: Sequence[tuple[str, str]] | None = None, alpha: float = 0.05,
                    delta_test: str = "permutation", n_sub_delta: int | None = None,
                    n_sub_tau: int | None = None, seed: int = config.EASE_SEED) -> RegimeComparison:
    r"""So sánh EASE giữa hai chế độ cùng $n$ và cùng $k$ (chỉ $\Gamma^L$).

    * **Mẫu con**: ``n_sub`` mẫu $n$ phiên lấy theo khối không hoàn lại (``block_subsample``); chế độ đúng bằng $n$
      thì cố định (không rút). Mỗi mẫu cho $\tau_r$ giữa hai thứ tự EASE.
    * **Kiểm định $\tau$** (phương án A): $T = \frac{1}{R_\tau}\sum_{r \le R_\tau} \tau_r$, trung bình $\tau$ của
      ``n_sub_tau`` mẫu con ĐẦU TIÊN (mặc định ``DEFAULT_N_SUB_TAU`` = 5, tạm; thuộc $[1, n_{sub}]$).
      Null hoán vị dựng ĐÚNG như $\hat\Delta$: mỗi lần hoán vị trộn khối hai chế độ, chia thành A* (cỡ $N_A$) và
      B* (cỡ $N_B$), rút $R_\tau$ mẫu con $n$ phiên từ mỗi bên, tính $T^*$ cùng công thức.
      $p_\tau = (1 + \#\{T^*_m \le T\})/(1 + M)$ (một phía; $\tau$ thấp = thứ tự khác nhau). Mỗi lần hoán vị dùng
      CHUNG một lưới khối/mẫu con cho $T^*$ và $\Delta^*$: các mẫu con đầu của A*, B* làm cả $\Delta^*$
      (``n_sub_delta`` mẫu đầu) lẫn $T^*$ (``n_sub_tau`` mẫu đầu), giống hệt quan hệ giữa $T$ và $\hat\Delta$ quan sát
      nên phân phối null của từng thống kê vẫn đúng (chỉ chúng phụ thuộc nhau). Cột ``p_r`` trong bảng ``tau`` chỉ để
      tham khảo (so $\tau_r$ với các $\tau^*$ đơn lẻ), KHÔNG dùng để quyết định. Quy tắc 2 x trung vị đã bỏ.
    * **$\Delta\Gamma^L_{ij}$** (B trừ A): $\hat\Delta$ = trung bình của ``n_sub_delta`` mẫu con ĐẦU TIÊN (mặc định
      ``DEFAULT_N_SUB_DELTA`` = 5, tạm; nhỏ hơn ``n_sub`` để giữ chi phí). Mọi p-value và khoảng tin cậy dựng ĐÚNG như
      $\hat\Delta$ (cùng quy trình lấy trung bình ``n_sub_delta`` mẫu con), nên khớp đại lượng được báo:
      - ``delta_test="permutation"`` (MẶC ĐỊNH): mỗi lần hoán vị trộn khối của hai chế độ, chia lại thành A* (cỡ $N_A$)
        và
        B* (cỡ $N_B$) rồi chạy lại cả quy trình lấy mẫu con + trung bình;
        $p_{ij} = (1 + \#\{|\Delta^*| \ge |\hat\Delta|\})/(1+M)$.
        Lý do chọn: bootstrap kiểu cũ chỉ cho $\Delta^*$ của MỘT mẫu con nên so với $\hat\Delta$ trung bình
        nhiều mẫu con thì
        quá bảo thủ (đo dưới H0: 0,004 ở 300/900, ``n_sub`` = 30).
      - ``"bootstrap"``: p hai phía kiểu "basic" $(1 + \#\{|\Delta^*_b - \hat\Delta| \ge |\hat\Delta|\})/(1+B)$.
      - Khoảng tin cậy phân vị 2,5% - 97,5% luôn từ ``n_boot`` bootstrap khối trong đoạn: mỗi lần bootstrap CẢ chế độ
        (cỡ
        $N_A$, $N_B$) rồi lấy ``n_sub_delta`` mẫu con và trung bình, tức cùng đại lượng với $\hat\Delta$.
      Benjamini-Hochberg trên mọi cạnh được chọn (mặc định mọi cặp $i \ne j$).
    * Ba dòng hạt giống tách biệt (mẫu con quan sát, hoán vị chung cho $T$ và $\Delta$, bootstrap): đổi ``n_boot``
      không đổi bảng $\tau$.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data phải là DataFrame")
    _check_index(data.index, "chỉ số của data")
    if data.shape[1] < 2:
        raise ValueError("data cần ít nhất 2 cột")
    if len(regimes) != 2 or regimes[0] == regimes[1] or any(r not in STATES for r in regimes):
        raise ValueError(f"regimes phải là hai phần tử KHÁC nhau của {STATES}")
    if delta_test not in DELTA_TESTS:
        raise ValueError(f"delta_test phải thuộc {DELTA_TESTS}")
    if min(n_sub, n_boot, n_perm) < 1:
        raise ValueError("n_sub, n_boot, n_perm phải >= 1")
    if n_sub_delta is not None and not 1 <= n_sub_delta <= n_sub:
        raise ValueError("n_sub_delta phải thuộc [1, n_sub]")
    if n_sub_tau is not None and not 1 <= n_sub_tau <= n_sub:
        raise ValueError("n_sub_tau phải thuộc [1, n_sub]")
    reg = align_labels(reg, data.index)
    a, b = regimes
    spells = {r: reg.spells[reg.spells["regime"] == r].reset_index(drop=True) for r in regimes}
    size = {r: int(spells[r]["n"].sum()) for r in regimes}
    if min(size.values()) == 0:
        raise ValueError(f"thiếu phiên của chế độ {[r for r in regimes if size[r] == 0]}")
    arr = data.to_numpy(dtype=float)
    used = np.concatenate([reg.positions(a), reg.positions(b)])
    if not np.isfinite(arr[used]).all():
        raise ValueError("Dữ liệu trong phiên thuộc chế độ chứa NaN/inf — hãy căn chỉnh/loại bỏ trước")
    p = arr.shape[1]
    n = min(size.values()) if n is None else int(n)
    if not 1 <= n <= min(size.values()):
        raise ValueError(f"n={n} vượt kích thước chế độ nhỏ nhất ({min(size.values())})")
    if n <= p:
        raise ValueError(f"n={n} phải lớn hơn số cột p={p}")
    k = default_k(n) if k is None else int(k)
    if not 1 < k < n:
        raise ValueError(f"k phải thoả 1 < k < n (k={k}, n={n})")
    if not 1 <= block_size <= n:
        raise ValueError("block_size phải thuộc [1, n]")
    names = list(map(str, data.columns))
    if edges is None:
        edge_idx = [(i, j) for i in range(p) for j in range(p) if i != j]
    else:
        edge_idx = []
        for i, j in edges:
            if i == j or str(i) not in names or str(j) not in names:
                raise ValueError("edges cần chứa cặp hai cột khác nhau có trong data")
            edge_idx.append((names.index(str(i)), names.index(str(j))))
        if not edge_idx:
            raise ValueError("edges rỗng")
    ei, ej = np.asarray(edge_idx).T

    ss_sub, ss_perm, ss_boot = np.random.SeedSequence(seed).spawn(3)
    rng_sub, rng_perm, rng_boot = (np.random.default_rng(s) for s in (ss_sub, ss_perm, ss_boot))

    bounds = {r: _bounds(spells[r]) for r in regimes}                                  # tính trước một lần
    chopped = {r: _chop(*bounds[r], block_size) for r in regimes}
    candidates = {r: _candidates(*bounds[r], block_size) for r in regimes}
    fixed = size[a] == n and size[b] == n
    r_eff = 1 if fixed else n_sub
    r_delta = min(r_eff, n_sub_delta if n_sub_delta is not None else DEFAULT_N_SUB_DELTA)
    r_tau = min(r_eff, n_sub_tau if n_sub_tau is not None else DEFAULT_N_SUB_TAU)
    gam = {a: np.empty((r_eff, p, p)), b: np.empty((r_eff, p, p))}
    ords = {a: np.empty((r_eff, p), dtype=int), b: np.empty((r_eff, p), dtype=int)}
    tau_r = np.empty(r_eff)
    for r in range(r_eff):
        for regime in regimes:
            rows = (np.concatenate(chopped[regime]) if size[regime] == n
                    else np.sort(_shuffled(chopped[regime], rng_sub)[:n]))
            gam[regime][r], ords[regime][r] = _gamma_and_order(arr, rows, k)
        tau_r[r] = order_agreement(ords[a][r], ords[b][r])

    t_obs = float(tau_r[:r_tau].mean())
    g_mean = {r: gam[r][:r_delta].mean(axis=0) for r in regimes}
    delta_hat = (g_mean[b] - g_mean[a])[ei, ej]

    # Delta-hat = trung bình của r_delta mẫu con ĐẦU TIÊN; T = trung bình tau của r_tau mẫu con đầu; null tái tạo y hệt

    def estimate(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray], total_a: int, total_b: int,
                 rng: np.random.Generator) -> np.ndarray:
        ga = _mean_gamma(arr, blocks_a, total_a, n, k, r_delta, rng)
        gb = _mean_gamma(arr, blocks_b, total_b, n, k, r_delta, rng)
        return (gb - ga)[ei, ej]

    boot = np.empty((n_boot, len(edge_idx)))
    for t in range(n_boot):
        boots = {r: _split_draws(*_draw_blocks(*candidates[r], size[r], rng_boot)) for r in regimes}
        boot[t] = estimate(boots[a], boots[b], size[a], size[b], rng_boot)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    pooled = chopped[a] + chopped[b]
    lengths = np.array([len(x) for x in pooled])
    r_null = r_tau if delta_test == "bootstrap" else max(r_tau, r_delta)
    t_null = np.empty(n_perm)
    tau_single = np.empty((n_perm, r_tau))
    null_delta = np.empty((n_perm, len(edge_idx))) if delta_test == "permutation" else None   # bootstrap: không cần
    for m in range(n_perm):
        order = rng_perm.permutation(len(pooled))
        cut_a, cut_b = _cut_blocks([pooled[i] for i in order], lengths[order], size[a])
        ga, oa = _subsample_stats(arr, cut_a, size[a], n, k, r_null, rng_perm)
        gb, ob = _subsample_stats(arr, cut_b, size[b], n, k, r_null, rng_perm)
        for r in range(r_tau):                     # chế độ cỡ đúng n chỉ có 1 mẫu cố định: dùng lại cho mọi r
            tau_single[m, r] = order_agreement(oa[min(r, len(oa) - 1)], ob[min(r, len(ob) - 1)])
        t_null[m] = tau_single[m].mean()
        if null_delta is not None:
            null_delta[m] = (gb[:r_delta].mean(axis=0) - ga[:r_delta].mean(axis=0))[ei, ej]
    p_tau = (1.0 + np.count_nonzero(t_null <= t_obs + TAU_EPS)) / (1.0 + n_perm)
    sorted_single = np.sort(tau_single.ravel())
    p_r = (1.0 + np.searchsorted(sorted_single, tau_r + TAU_EPS, side="right")) / (1.0 + sorted_single.size)
    tau_table = pd.DataFrame({"r": np.arange(r_eff), "tau": tau_r, "p_r": p_r})
    tau_summary = {"tau_mean": float(tau_r.mean()), "tau_median": float(np.median(tau_r)), "tau_stat": t_obs,
                   "p_tau": float(p_tau), "n_perm": float(n_perm), "n_sub": float(r_eff), "n_sub_tau": float(r_tau)}
    if delta_test == "bootstrap":
        extreme = np.abs(boot - delta_hat) >= np.abs(delta_hat)
        p_edge = (1.0 + extreme.sum(axis=0)) / (1.0 + n_boot)
    else:
        p_edge = (1.0 + (np.abs(null_delta) >= np.abs(delta_hat)).sum(axis=0)) / (1.0 + n_perm)
    reject, q_bh = benjamini_hochberg(p_edge, alpha)
    delta = pd.DataFrame({"nguyen_nhan": [names[i] for i in ei], "ket_qua": [names[j] for j in ej],
                          "gamma_a": g_mean[a][ei, ej], "gamma_b": g_mean[b][ei, ej], "chenh_lech": delta_hat,
                          "ci_025": lo, "ci_975": hi, "p": p_edge, "q_bh": q_bh, "co_y_nghia": reject})
    meta: dict[str, object] = {"n_a": size[a], "n_b": size[b], "n_sub_hieu_dung": r_eff,
                               "n_sub_delta_hieu_dung": r_delta, "n_sub_tau_hieu_dung": r_tau, "delta_test": delta_test,
                               "n_boot": n_boot, "n_perm": n_perm, "alpha": alpha, "seed": seed,
                               "method": reg.method, "n_edges": len(edge_idx), "reject_bh": int(reject.sum())}
    return RegimeComparison(
        regimes=(a, b), series=series, n=n, k=k, block_size=block_size, tau=tau_table, tau_summary=tau_summary,
        tau_null=t_null, gamma={r: pd.DataFrame(g_mean[r], index=names, columns=names) for r in regimes},
        delta=delta, orders=ords,
        precedence={r: pd.DataFrame(precedence_matrix(ords[r]), index=names, columns=names) for r in regimes},
        meta=meta)
