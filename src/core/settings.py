"""Cấu hình một lần chạy (đặt bởi CLI hoặc notebook qua ``config.RUN``)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RunSettings:
    """Tham số điều khiển cách chạy, không ảnh hưởng tới kết quả thống kê (trừ ``quick``).

    Attributes:
        n_jobs: số tiến trình song song (-1 = mọi lõi, 1 = tuần tự). Không nằm trong khoá đệm.
        cache: đọc/ghi kết quả mô phỏng trong ``data/interim``.
        quick: chế độ thử nghiệm nhanh (ít lần lặp), ghi vào ``report/_quick`` thay vì ``report``.
        n_reps: số lần lặp Monte Carlo mỗi kịch bản (E5).
        bench_reps: số lần lặp của benchmark phương pháp (E0).
    """

    n_jobs: int = -1
    cache: bool = True
    quick: bool = False
    n_reps: int = 30
    bench_reps: int = 20
