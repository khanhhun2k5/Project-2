"""Song song hoá vòng lặp ngoài cùng bằng joblib (loky), giữ nguyên thứ tự và kết quả.

Quy ước tái lập: hạt giống được rút ở tiến trình cha theo CHỈ SỐ tác vụ (``spawn_seeds``),
mỗi tác vụ tự tạo ``default_rng`` từ hạt giống của nó; kết quả trả về theo đúng thứ tự tác vụ.
Mọi tác vụ chạy với BLAS đơn luồng (kể cả khi ``n_jobs = 1``) nên kết quả không phụ thuộc ``n_jobs``.
Không lồng song song: hàm chạy trong ``pmap`` luôn gọi ``pmap`` lồng bên trong ở chế độ tuần tự.

Module này không import matplotlib/pandas-plotting để worker khởi động nhanh.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

T = TypeVar("T")

_IN_PMAP = False        # đang chạy bên trong một tác vụ pmap (worker hoặc vòng tuần tự)


def resolve_n_jobs(n_jobs: int | None = None) -> int:
    r"""``None`` $\to$ ``config.RUN.n_jobs``; ``-1`` $\to$ mọi lõi; ``-2`` $\to$ mọi lõi trừ một; ``0`` không hợp lệ."""
    if n_jobs is None:
        from .. import config
        n_jobs = config.RUN.n_jobs
    if n_jobs == 0:
        raise ValueError("n_jobs không được bằng 0")
    if _IN_PMAP:
        return 1
    if n_jobs < 0:
        return max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    return int(n_jobs)


def spawn_seeds(seed: int, *shape: int) -> list[np.random.SeedSequence]:
    """Duỗi phẳng ``SeedSequence(seed).spawn(shape[0])`` rồi mỗi con ``.spawn(shape[1])``... theo thứ tự C.

    Giống hệt vòng lặp lồng ``for child in root.spawn(a): for ss in child.spawn(b)``.
    """
    level = [np.random.SeedSequence(seed)]
    for m in shape:
        level = [child for ss in level for child in ss.spawn(m)]
    return level


def _call(fn: Callable[..., T], task: tuple) -> T:
    """Chạy một tác vụ với cờ chống song song lồng (đặt cả trong worker lẫn vòng tuần tự)."""
    global _IN_PMAP
    previous, _IN_PMAP = _IN_PMAP, True
    try:
        return fn(*task)
    finally:
        _IN_PMAP = previous


def pmap(fn: Callable[..., T], tasks: Sequence[tuple], n_jobs: int | None = None) -> list[T]:
    """``[fn(*t) for t in tasks]`` song song, giữ thứ tự.

    Chạy tuần tự (vẫn với BLAS 1 luồng) khi ``n_jobs`` hiệu dụng bằng 1, khi đang ở trong một tác vụ
    ``pmap`` khác, hoặc khi số tác vụ ít hơn ``2 * n_jobs`` (chi phí khởi động worker lớn hơn lợi ích).
    ``fn`` phải được định nghĩa ở mức module và các tác vụ phải pickle được.
    """
    tasks = list(tasks)
    workers = resolve_n_jobs(n_jobs)
    if workers == 1 or len(tasks) < 2 * workers:
        with threadpool_limits(limits=1):
            return [_call(fn, t) for t in tasks]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=workers, batch_size="auto")(delayed(_call)(fn, t) for t in tasks)
