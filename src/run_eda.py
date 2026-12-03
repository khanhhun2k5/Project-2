"""Tương thích cũ: ``python -m src.run_eda`` = ``python -m src eda`` (xem ``src/cli.py``)."""
from __future__ import annotations

import sys

from .cli import main as cli_main


def main() -> int:
    return cli_main(["eda", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
