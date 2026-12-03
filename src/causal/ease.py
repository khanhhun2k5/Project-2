r"""EASE — Extremal Ancestral SEarch (Gnecco, Meinshausen, Peters & Engelke, 2021).

Port Python của gói R ``causalXtreme`` (https://github.com/nicolagnecco/causalXtreme,
GPL-3): các hàm ``causal_tail_coeff``, ``causal_tail_matrix``, ``ease`` và tiện ích đồ thị
``get_ancestors``, ``compute_caus_order``, ``compute_ancestral_distance``.
Tính tương đương với bản R được kiểm tra trong ``test/test_ease_r_parity.py``.

Mô hình: SCM tuyến tính $X = B^\top X + \varepsilon$ trên DAG, nhiễu $\varepsilon_j$ độc lập,
biến thiên chính quy cùng chỉ số đuôi $\alpha$.

Dự án dùng **hệ số đuôi nhân quả bên trái** (đuôi lỗ), là $\Gamma$ của $-X$:

    $\Gamma^L_{ij} = \lim_{u \to 1} E[\, 1 - F_j(X_j) \mid F_i(X_i) < 1 - u \,]$

bằng 1 nếu $i$ là tổ tiên của $j$ (hệ số dương) và nhỏ hơn 1 nếu không. EASE chọn lần lượt
nút có $\max_i \Gamma^L_{ij}$ nhỏ nhất, loại hàng tương ứng rồi lặp lại. Các dạng của bản R
(``tail="both"`` là $\Psi$ hai đuôi, ``tail="upper"`` là $\Gamma$ đuôi trên) giữ lại để đối chiếu
với ``causalXtreme`` trong test.

Quy ước chỉ số: 0-based; ``dag[i, j] = 1`` nghĩa là cạnh i $\to$ j.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ArrayLike = np.ndarray | pd.DataFrame


# ---------------------------------------------------------------------------
# Hệ số đuôi nhân quả
# ---------------------------------------------------------------------------

def default_k(n: int) -> int:
    """Ngưỡng mặc định của causalXtreme: ``k = floor(n^0.4)``."""
    return int(np.floor(n ** 0.4))


TAILS = ("lower", "upper", "both")
DEFAULT_TAIL = "lower"          # chỉ dùng hệ số đuôi nhân quả bên trái trong phân tích


def resolve_tail(tail: str | None = None, both_tails: bool | None = None) -> str:
    r"""``both_tails`` (API cũ, như bản R) ghi đè ``tail`` khi được truyền: True $\to$ "both", False $\to$ "upper"."""
    if both_tails is not None:
        return "both" if both_tails else "upper"
    tail = DEFAULT_TAIL if tail is None else tail
    if tail not in TAILS:
        raise ValueError(f"tail phải thuộc {TAILS}")
    return tail


def _check_k(n: int, k: int) -> None:
    if k <= 1 or k >= n:
        raise ValueError("k phải lớn hơn 1 và nhỏ hơn n")


def rank_columns(data: np.ndarray) -> np.ndarray:
    """Hạng theo cột, hoà xếp theo thứ tự xuất hiện (tương đương ``ties.method = "first"`` của R)."""
    arr = np.asarray(data, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("Dữ liệu không được chứa NaN — hãy căn chỉnh/loại bỏ trước")
    return rankdata(arr, method="ordinal", axis=0).astype(float)


def causal_tail_coeff(v1: np.ndarray, v2: np.ndarray, k: int | None = None,
                      to_rank: bool = True, both_tails: bool | None = None, tail: str | None = None) -> float:
    r"""Ước lượng hệ số đuôi nhân quả từ ``v1`` tới ``v2``: mặc định $\Gamma^L$ (đuôi trái).

    ``tail="upper"``/``"both"`` giống hệt ``causalXtreme::causal_tail_coeff`` (một đuôi / hai đuôi;
    với hai đuôi k bị làm tròn xuống số chẵn, lấy k/2 quan sát lớn nhất và k/2 nhỏ nhất của ``v1``).
    ``tail="lower"`` là $\Gamma$ đuôi trên của $(-v_1, -v_2)$.
    """
    tail = resolve_tail(tail, both_tails)
    v1 = np.asarray(v1, dtype=float).ravel()
    v2 = np.asarray(v2, dtype=float).ravel()
    if tail == "lower":
        v1, v2 = -v1, -v2
    if v1.size != v2.size:
        raise ValueError("v1 và v2 phải cùng độ dài")
    if np.isnan(v1).any() or np.isnan(v2).any():
        raise ValueError("Dữ liệu không được chứa NaN — hãy căn chỉnh/loại bỏ trước")
    n = v1.size
    k = default_k(n) if k is None else int(k)
    _check_k(n, k)
    if to_rank:
        r1 = rankdata(v1, method="ordinal").astype(float)
        r2 = rankdata(v2, method="ordinal").astype(float)
    else:
        r1, r2 = v1, v2
    if tail == "both":
        k = (k // 2) * 2
        sel = (r1 > n - k / 2) | (r1 <= k / 2)
        return float(np.sum(2 * np.abs(r2[sel] - (n + 1) / 2)) / (k * n))
    return float(np.sum(r2[r1 > n - k]) / (k * n))


def causal_tail_matrix(data: ArrayLike, k: int | None = None, both_tails: bool | None = None,
                       tail: str | None = None) -> np.ndarray:
    r"""Ma trận $p \times p$ với phần tử $(i, j)$ = hệ số đuôi nhân quả $i \to j$; đường chéo = NaN.

    Bản vector hoá của ``causalXtreme::causal_tail_matrix`` (cùng kết quả, $O(n p^2)$).
    Mặc định ``tail="lower"`` ($\Gamma^L$).
    """
    tail = resolve_tail(tail, both_tails)
    arr = np.asarray(data, dtype=float)
    ranks = rank_columns(-arr if tail == "lower" else arr)
    n, p = ranks.shape
    k = default_k(n) if k is None else int(k)
    _check_k(n, k)
    if tail == "both":
        k = (k // 2) * 2
        mask = (ranks > n - k / 2) | (ranks <= k / 2)
        values = 2 * np.abs(ranks - (n + 1) / 2)
    else:
        mask = ranks > n - k
        values = ranks
    mat = (mask.astype(float).T @ values) / (k * n)
    np.fill_diagonal(mat, np.nan)
    return mat


# ---------------------------------------------------------------------------
# Thuật toán EASE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EaseResult:
    r"""Kết quả EASE.

    Attributes:
        order: thứ tự nhân quả ước lượng (chỉ số cột, nút gốc trước).
        labels: tên biến theo ``order``.
        tail_matrix: ma trận hệ số đuôi đầy đủ (mặc định $\Gamma^L$), hàng = nguyên nhân, cột = kết quả.
        scores: $\max_i \Gamma^L_{i,\text{chọn}}$ tại mỗi bước (giá trị được cực tiểu hoá).
        margins: khoảng cách tới ứng viên tốt thứ hai ở mỗi bước (nhỏ $\Rightarrow$ thứ tự kém chắc chắn).
        k: số quan sát cực trị đã dùng.
    """

    order: np.ndarray
    labels: tuple[str, ...]
    tail_matrix: np.ndarray
    scores: np.ndarray
    margins: np.ndarray
    k: int
    both_tails: bool = False
    variable_names: tuple[str, ...] = field(default_factory=tuple)
    tail: str = DEFAULT_TAIL

    def position(self) -> pd.Series:
        """Vị trí (0 = gốc) của từng biến trong thứ tự."""
        pos = np.empty_like(self.order)
        pos[self.order] = np.arange(self.order.size)
        return pd.Series(pos, index=list(self.variable_names), name="position")

    def matrix_frame(self) -> pd.DataFrame:
        names = list(self.variable_names)
        return pd.DataFrame(self.tail_matrix, index=names, columns=names)

    def steps_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"step": np.arange(1, self.order.size + 1), "variable": self.labels,
                             "max_gamma": self.scores, "margin": self.margins})


def ease_order_from_matrix(tail_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chạy vòng tìm kiếm của EASE trên ma trận hệ số đuôi cho sẵn.

    Bám sát ``causalXtreme::ease``: ở mỗi bước chọn cột có max (bỏ NaN) nhỏ nhất trong các
    nút còn lại, hoà thì lấy chỉ số nhỏ nhất (như ``which.min``), rồi xoá hàng của nút vừa chọn.
    """
    mat = np.array(tail_matrix, dtype=float, copy=True)
    d = mat.shape[0]
    if mat.shape != (d, d) or d < 2:
        raise ValueError(r"tail_matrix phải là ma trận vuông cấp >= 2")
    order: list[int] = []
    scores, margins = [], []
    avail = list(range(d))
    with np.errstate(all="ignore"):
        for step in range(d):
            if step == d - 1:
                chosen, score, margin = avail[0], np.nan, np.nan
            else:
                col_max = np.array([np.nanmax(mat[:, j]) for j in avail])
                idx = int(np.argmin(col_max))       # argmin trả chỉ số nhỏ nhất khi hoà
                chosen, score = avail[idx], float(col_max[idx])
                rest = np.delete(col_max, idx)
                margin = float(rest.min() - score) if rest.size else np.nan
            order.append(chosen)
            scores.append(score)
            margins.append(margin)
            mat[chosen, :] = np.nan
            avail.remove(chosen)
    return np.array(order), np.array(scores), np.array(margins)


def ease(data: ArrayLike, k: int | None = None, both_tails: bool | None = None,
         tail: str | None = None) -> EaseResult:
    r"""Ước lượng thứ tự nhân quả bằng EASE.

    Args:
        data: ma trận $n \times p$ (hoặc DataFrame; tên cột được giữ làm nhãn), không chứa NaN.
        k: số quan sát cực trị; mặc định $\lfloor n^{0.4} \rfloor$ như bản R.
        both_tails: API cũ của bản R (True $\Rightarrow$ $\Psi$ hai đuôi, False $\Rightarrow$ $\Gamma$ đuôi trên); ghi đè ``tail``.
        tail: ``"lower"`` (mặc định, $\Gamma^L$), ``"upper"`` hoặc ``"both"``.
    """
    tail = resolve_tail(tail, both_tails)
    names = tuple(map(str, data.columns)) if isinstance(data, pd.DataFrame) else ()
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(r"data phải có dạng n x p với p >= 2")
    names = names or tuple(f"X{j + 1}" for j in range(arr.shape[1]))
    n = arr.shape[0]
    k_used = default_k(n) if k is None else int(k)
    mat = causal_tail_matrix(arr, k_used, tail=tail)
    order, scores, margins = ease_order_from_matrix(mat)
    k_eff = (k_used // 2) * 2 if tail == "both" else k_used
    return EaseResult(order=order, labels=tuple(names[i] for i in order), tail_matrix=mat,
                      scores=scores, margins=margins, k=k_eff, both_tails=tail == "both",
                      variable_names=names, tail=tail)


# ---------------------------------------------------------------------------
# Tiện ích đồ thị
# ---------------------------------------------------------------------------

def _check_binary(dag: np.ndarray) -> np.ndarray:
    dag = np.asarray(dag)
    if dag.ndim != 2 or dag.shape[0] != dag.shape[1] or not np.isin(dag, (0, 1)).all():
        raise ValueError("dag phải là ma trận vuông nhị phân (0/1)")
    return dag.astype(int)


def get_ancestors(dag: np.ndarray) -> np.ndarray:
    """``A[i, j] = 1`` nếu i là tổ tiên của j (kể cả i = j). Bao đóng bắc cầu."""
    dag = _check_binary(dag)
    p = dag.shape[0]
    reach = np.eye(p, dtype=int) | dag
    for _ in range(p):
        new = ((reach @ reach) > 0).astype(int)
        if np.array_equal(new, reach):
            break
        reach = new
    return reach


def compute_caus_order(dag: np.ndarray) -> np.ndarray:
    """Một thứ tự topo của DAG (nút không có cha trước); lỗi nếu có chu trình."""
    dag = _check_binary(dag)
    remaining = list(range(dag.shape[0]))
    order: list[int] = []
    while remaining:
        sub = dag[np.ix_(remaining, remaining)]
        roots = [remaining[i] for i in np.flatnonzero(sub.sum(axis=0) == 0)]
        if not roots:
            raise ValueError("Đồ thị có chu trình")
        order.extend(roots)
        remaining = [v for v in remaining if v not in roots]
    return np.array(order)


def compute_ancestral_distance(dag: np.ndarray, caus_order: np.ndarray) -> float:
    r"""Tỷ lệ cặp (tổ tiên, hậu duệ) bị đảo chiều trong ``caus_order`` — thuộc [0, 1].

    Bằng số cặp (i, j) với i là tổ tiên của j nhưng i đứng sau j, chia cho p(p-1)/2.
    """
    order = np.asarray(caus_order, dtype=int)
    anc = get_ancestors(dag)
    p = anc.shape[0]
    if sorted(order.tolist()) != list(range(p)):
        raise ValueError("caus_order phải là hoán vị của 0..p-1")
    anc_ord = anc[np.ix_(order, order)]
    return float(np.tril(anc_ord, k=-1).sum() / (p * (p - 1) / 2))


def ancestral_inversion_rate(dag: np.ndarray, caus_order: np.ndarray) -> float:
    """Tỷ lệ quan hệ tổ tiên–hậu duệ bị đảo chiều (chia cho số cặp có quan hệ tổ tiên).

    Khác ``compute_ancestral_distance`` (chia cho mọi cặp): không phụ thuộc độ thưa của DAG,
    thứ tự ngẫu nhiên cho giá trị kỳ vọng 0.5. NaN nếu DAG không có cạnh.
    """
    anc = get_ancestors(dag)
    p = anc.shape[0]
    n_anc = int(anc.sum() - p)
    if n_anc == 0:
        return float("nan")
    return compute_ancestral_distance(dag, caus_order) * (p * (p - 1) / 2) / n_anc


def order_agreement(order_a: np.ndarray, order_b: np.ndarray) -> float:
    r"""Kendall $\tau$ giữa hai thứ tự (1 = trùng hoàn toàn, -1 = đảo ngược)."""
    from scipy.stats import kendalltau
    a, b = np.asarray(order_a), np.asarray(order_b)
    pos_a = np.empty_like(a)
    pos_b = np.empty_like(b)
    pos_a[a] = np.arange(a.size)
    pos_b[b] = np.arange(b.size)
    return float(kendalltau(pos_a, pos_b).statistic)


def precedence_matrix(orders: np.ndarray) -> np.ndarray:
    """``P[i, j]`` = tỷ lệ các thứ tự (hàng của ``orders``) trong đó i đứng trước j."""
    orders = np.atleast_2d(np.asarray(orders, dtype=int))
    m, p = orders.shape
    pos = np.empty_like(orders)
    rows = np.arange(m)[:, None]
    pos[rows, orders] = np.arange(p)[None, :]
    prec = (pos[:, :, None] < pos[:, None, :]).mean(axis=0)
    np.fill_diagonal(prec, np.nan)
    return prec
