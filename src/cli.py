"""CLI chung: ``python -m src eda|ease|all [--n-jobs N] [--reps R] [--bench-reps B] [--quick] [--no-cache]``."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import config
from .core import logging as run_logging
from .core.settings import RunSettings

QUICK_REPS, QUICK_BENCH_REPS = 3, 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src", description=__doc__)
    parser.add_argument("command", choices=["eda", "ease", "all"],
                        help="eda: quy trình EDA; ease: quy trình EASE (cần data/processed); all: cả hai")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help=r"số tiến trình song song (-1 = mọi lõi; RAM <= 8 GB nên dùng 4; 1 = tuần tự)")
    parser.add_argument("--reps", type=int, default=None, help="số lần lặp Monte Carlo mỗi kịch bản (mặc định 30)")
    parser.add_argument("--bench-reps", type=int, default=None, help="số lần lặp benchmark phương pháp (mặc định 20)")
    parser.add_argument("--quick", action="store_true",
                        help=rf"chạy thử: reps={QUICK_REPS}, bench-reps={QUICK_BENCH_REPS}, bootstrap <= 20 lần; "
                             "ghi báo cáo vào report/_quick, không ghi đè report/ và data/processed")
    parser.add_argument("--no-cache", action="store_true", help="bỏ qua đệm trong data/interim (vẫn làm mới file đệm)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[str, RunSettings, str]:
    """Trả về (lệnh, RunSettings, mức log)."""
    args = build_parser().parse_args(argv)
    if args.n_jobs == 0:
        build_parser().error("--n-jobs không được bằng 0")
    for flag, value in (("--reps", args.reps), ("--bench-reps", args.bench_reps)):
        if value is not None and value < 1:
            build_parser().error(rf"{flag} phải >= 1")
    reps = args.reps if args.reps is not None else (QUICK_REPS if args.quick else RunSettings.n_reps)
    bench = args.bench_reps if args.bench_reps is not None else (QUICK_BENCH_REPS if args.quick
                                                                else RunSettings.bench_reps)
    settings = RunSettings(n_jobs=args.n_jobs, cache=not args.no_cache, quick=args.quick,
                           n_reps=reps, bench_reps=bench)
    return args.command, settings, args.log_level


def apply_settings(settings: RunSettings) -> None:
    """Gán vào ``config.RUN`` tại chỗ (mọi module đọc ``config.RUN.<trường>`` lúc gọi)."""
    for name, value in vars(settings).items():
        setattr(config.RUN, name, value)


def _use_utf8_console() -> None:
    """Console Windows mặc định cp1252 không in được tiếng Việt."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _use_utf8_console()
    command, settings, level = parse_args(argv)
    apply_settings(settings)
    log_dir = config.log_dir()
    run_logging.setup_logging(level, log_dir / f"{command}.log")
    log = run_logging.get_logger()
    log.info("Chạy '%s' với %s", command, settings)
    t0 = time.perf_counter()
    outputs: list[Path] = []
    if command in ("eda", "all"):
        from .eda import run_all as run_eda
        outputs.append(run_eda())
    if command in ("ease", "all"):
        from .ease import run_all as run_ease
        outputs.append(run_ease(n_reps=settings.n_reps, bench_reps=settings.bench_reps))
    timings = run_logging.write_timings(log_dir / f"timings_{command}.csv")
    log.info("Hoàn tất sau %.0fs. Báo cáo: %s. Thời gian từng bước: %s",
             time.perf_counter() - t0, ", ".join(map(str, outputs)), timings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
