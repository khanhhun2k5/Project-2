"""Ghi log theo bước kèm thời gian chạy: ``@timed_step`` giữ nguyên chữ ký hàm (notebook không đổi)."""
from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pandas as pd

F = TypeVar("F", bound=Callable)

LOGGER_NAME = "idea3"
TIMINGS: list[dict[str, object]] = []        # (bước, giây) theo thứ tự hoàn thành, dùng cho ``write_timings``


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(level: str = "INFO", logfile: Path | None = None) -> None:
    """Gắn handler console (và file nếu có) cho logger của dự án; gọi lại sẽ thay handler cũ."""
    logger = get_logger()
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if logfile is not None:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logging.captureWarnings(True)                        # warnings.warn (vd. dự phòng Rank PC) vào cùng log
    pywarn = logging.getLogger("py.warnings")
    pywarn.propagate = False
    for handler in list(pywarn.handlers):
        pywarn.removeHandler(handler)
    for handler in handlers:
        pywarn.addHandler(handler)


def timed_step(name: str | None = None) -> Callable[[F], F]:
    """Decorator: log thời gian của một bước và ghi vào ``TIMINGS``."""
    def decorate(fn: F) -> F:
        label = name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            logger.info("%s ...", label)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                seconds = time.perf_counter() - t0
                TIMINGS.append({"step": label, "seconds": round(seconds, 2)})
                logger.info("%s xong sau %.1fs", label, seconds)
        return wrapper  # type: ignore[return-value]
    return decorate


def write_timings(path: Path) -> Path:
    """Ghi bảng thời gian các bước đã chạy ra CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TIMINGS, columns=["step", "seconds"]).to_csv(path, index=False, encoding="utf-8-sig")
    return path
