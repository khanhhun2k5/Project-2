"""Tương thích cũ: ``python -m src.run_ease [--reps 30]`` = ``python -m src ease`` (xem ``src/cli.py``).

Cần chạy tiền xử lý EDA trước (``data/processed/*.parquet``).
"""
from __future__ import annotations

import sys

from .cli import main as cli_main


def main() -> int:
    return cli_main(["ease", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
