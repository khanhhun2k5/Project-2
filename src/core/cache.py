"""Đệm DataFrame kết quả nặng trong ``data/interim``: parquet + ``meta.json`` ghi lại khoá.

Khoá = tham số (``spec``) + phiên bản thuật toán (``version``), nên đổi thuật toán thì đệm cũ
không còn khớp. ``n_jobs`` KHÔNG thuộc khoá vì kết quả không phụ thuộc nó.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

import pandas as pd

from .. import config

log = logging.getLogger("idea3.cache")


def _jsonable(obj: object) -> object:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def cache_key(name: str, spec: Mapping, version: str) -> str:
    """Mã 12 ký tự từ tên, tham số và phiên bản."""
    payload = json.dumps({"name": name, "spec": _jsonable(spec), "version": version},
                         sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def data_fingerprint(obj: pd.DataFrame | pd.Series | Mapping | Path) -> str:
    """sha1 nội dung của DataFrame/Series (kèm chỉ số, tên cột) hoặc ``(kích thước, mtime)`` của file."""
    h = hashlib.sha1()
    if isinstance(obj, Path):
        st = obj.stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    elif isinstance(obj, Mapping):
        for key in sorted(obj, key=str):
            h.update(str(key).encode())
            h.update(data_fingerprint(obj[key]).encode())
    else:
        df = obj.to_frame() if isinstance(obj, pd.Series) else obj
        h.update("|".join(map(str, df.columns)).encode())
        h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def cache_path(name: str, spec: Mapping, version: str) -> Path:
    return config.DATA_INTERIM / f"{name}_{cache_key(name, spec, version)}.parquet"


def cached_frame(name: str, spec: Mapping, compute: Callable[[], pd.DataFrame], version: str,
                 enabled: bool | None = None,
                 validate: Callable[[pd.DataFrame], bool] | None = None) -> pd.DataFrame:
    r"""Đọc đệm nếu có (và ``validate`` chấp nhận), ngược lại gọi ``compute`` rồi ghi đệm.

    ``enabled=None`` $\to$ theo ``config.RUN.cache``; ``enabled=False`` luôn tính lại (và làm mới file đệm).
    """
    enabled = config.RUN.cache if enabled is None else enabled
    path = cache_path(name, spec, version)
    if enabled and path.exists():
        try:
            cached = pd.read_parquet(path)
        except Exception as err:                          # file dở (bị ngắt khi ghi) ⇒ tính lại
            log.warning("Bỏ đệm hỏng %s (%s) — tính lại", path.name, err)
        else:
            if validate is None or validate(cached):
                return cached
    out = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, lambda tmp: out.to_parquet(tmp))
    meta = {"name": name, "key": cache_key(name, spec, version), "version": version,
            "created": datetime.now().isoformat(timespec="seconds"), "spec": _jsonable(spec)}
    text = json.dumps(meta, ensure_ascii=False, indent=1, default=str)
    _atomic_write(path.with_suffix(".meta.json"), lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return out


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    """Ghi ra file tạm cùng thư mục rồi ``os.replace`` — không bao giờ để lại file đích dở dang."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
