r"""Khoảng cách can thiệp cấu trúc (SID — Peters & Bühlmann, 2015), thước đo dùng trong
Gnecco và cộng sự (2021, Mục 5.1) để so EASE với các phương pháp khác.

SID(G, H) đếm số cặp (i, j), i $\neq$ j, mà phân phối can thiệp p(x_j | do(x_i)) suy ra từ H
(bằng điều chỉnh theo cha của i trong H) SAI với mọi phân phối Markov theo DAG thật G:

* j $\in$ Pa_H(i): H kết luận "i không tác động j" $\Rightarrow$ đúng $\Leftrightarrow$ j không là hậu duệ của i trong G;
* ngược lại: đúng $\Leftrightarrow$ Z = Pa_H(i) là tập điều chỉnh hợp lệ cho (i, j) trong G (tiêu chí điều
  chỉnh tổng quát, Shpitser và cộng sự 2010): Z không chứa hậu duệ của nút nào nằm trên đường
  nhân quả i $\to$ … $\to$ j (trừ i), và Z d-tách i, j trong đồ thị bỏ cạnh đầu của các đường đó.

Một thứ tự nhân quả $\pi$ tương ứng với DAG đầy đủ (i $\to$ j nếu $\pi(i)$ < $\pi(j)$). SID chuẩn hoá chia cho
p(p - 1) $\in$ [0, 1] như trong bài báo. Quy ước: ``dag[i, j] = 1`` $\Leftrightarrow$ i $\to$ j.
"""
from __future__ import annotations

import numpy as np

from .ease import get_ancestors


def complete_dag_from_order(order: np.ndarray) -> np.ndarray:
    r"""DAG đầy đủ ứng với thứ tự: cạnh i $\to$ j khi i đứng trước j."""
    order = np.asarray(order, dtype=int)
    p = order.size
    if sorted(order.tolist()) != list(range(p)):
        raise ValueError("order phải là hoán vị của 0..p-1")
    pos = np.empty(p, dtype=int)
    pos[order] = np.arange(p)
    return (pos[:, None] < pos[None, :]).astype(int)


def _check_dag(dag: np.ndarray) -> np.ndarray:
    dag = np.asarray(dag)
    if dag.ndim != 2 or dag.shape[0] != dag.shape[1] or not np.isin(dag, (0, 1)).all():
        raise ValueError("dag phải là ma trận vuông nhị phân (0/1)")
    dag = dag.astype(bool)
    if np.diag(dag).any():
        raise ValueError("dag có khuyên")
    anc = get_ancestors(dag.astype(int)).astype(bool)
    if (anc & anc.T & ~np.eye(dag.shape[0], dtype=bool)).any():
        raise ValueError("dag có chu trình")
    return dag


def d_separated(dag: np.ndarray, x: int, y: int, z: set[int] | frozenset[int]) -> bool:
    """x ⫫ y | z trong DAG (đồ thị tổ tiên đạo đức hoá — Lauritzen 1990)."""
    if x in z or y in z:
        raise ValueError("x, y không được thuộc z")
    dag = np.asarray(dag, dtype=bool)
    anc = get_ancestors(dag.astype(int)).astype(bool)
    keep = anc[:, sorted({x, y} | set(z))].any(axis=1)          # tổ tiên của {x, y} ∪ z
    sub = dag & keep[:, None] & keep[None, :]
    moral = sub | sub.T
    for c in np.flatnonzero(keep):                               # nối các cha chung
        pa = np.flatnonzero(sub[:, c])
        moral[np.ix_(pa, pa)] = True
    np.fill_diagonal(moral, False)
    blocked = np.zeros(dag.shape[0], dtype=bool)
    blocked[list(z)] = True
    seen = np.zeros_like(blocked)
    stack = [x]
    seen[x] = True
    while stack:                                                 # duyệt trong đồ thị bỏ z
        v = stack.pop()
        if v == y:
            return False
        nxt = np.flatnonzero(moral[v] & keep & ~blocked & ~seen)
        seen[nxt] = True
        stack.extend(nxt.tolist())
    return True


def _valid_adjustment(dag: np.ndarray, anc: np.ndarray, i: int, j: int, z: frozenset[int]) -> bool:
    """Tiêu chí điều chỉnh tổng quát cho một cặp (i, j) trong DAG ``dag``."""
    desc_i = anc[i].copy()
    desc_i[i] = False
    on_causal = desc_i & anc[:, j]                               # W ≠ i trên đường i → … → j
    forb = anc[on_causal].any(axis=0) if on_causal.any() else np.zeros_like(desc_i)
    forb[i] = True
    if any(forb[v] for v in z):
        return False
    pbd = dag.copy()
    pbd[i, on_causal] = False                                    # bỏ cạnh đầu của đường nhân quả
    return d_separated(pbd, i, j, z)


def structural_intervention_distance(true_dag: np.ndarray, est_dag: np.ndarray,
                                     normalize: bool = False) -> float:
    r"""SID(G_thật, G_ước lượng). ``normalize`` $\Rightarrow$ chia cho p(p - 1)."""
    g = _check_dag(true_dag)
    h = _check_dag(est_dag)
    if g.shape != h.shape:
        raise ValueError("Hai DAG phải cùng kích thước")
    p = g.shape[0]
    anc = get_ancestors(g.astype(int)).astype(bool)              # anc[a, b]: a là tổ tiên (≤) của b
    wrong = 0
    for i in range(p):
        z = frozenset(np.flatnonzero(h[:, i]).tolist())
        for j in range(p):
            if j == i:
                continue
            if j in z:
                wrong += int(anc[i, j])                          # H nói "không tác động" nhưng có
            elif not _valid_adjustment(g, anc, i, j, z):
                wrong += 1
    return wrong / (p * (p - 1)) if normalize and p > 1 else float(wrong)


def sid_order(true_dag: np.ndarray, order: np.ndarray, normalize: bool = True) -> float:
    """SID của DAG đầy đủ suy từ thứ tự nhân quả ``order`` (thước đo trong bài báo)."""
    return structural_intervention_distance(true_dag, complete_dag_from_order(order), normalize)
