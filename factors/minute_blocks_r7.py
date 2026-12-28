"""第七轮。全日验 241 根，保存竞价和 48 个五分钟块。"""
import sys
from hashlib import sha256
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import CACHE, MINUTES, ROOT
from minute import FIELDS, GRID, VERSION

STORE = CACHE / "minute_blocks_r7"
TMP = ROOT / ".agent_runtime/tmp"


def divide(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan), where=y > 0)


def summarize(t, day):
    s = t["symbol"].combine_chunks().dictionary_encode()
    codes = pd.Index(s.dictionary.to_pylist())
    if s.null_count or not len(codes) or not codes.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all():
        raise ValueError(f"{day} 股票代码异常")
    ids = s.indices.to_numpy()
    grid = np.datetime64(day.date()) + GRID.astype("timedelta64[m]")
    ts = t["ts"].to_numpy()
    full = np.bincount(ids) == 241
    order = slice(None)
    if not (full.all() and (ids[1:] >= ids[:-1]).all() and (ts.reshape(-1, 241) == grid).all()):
        rows = np.flatnonzero(full[ids])
        order = rows[np.lexsort((ts[rows], ids[rows]))]

    def matrix(key):
        return t[key].to_numpy()[order].reshape(-1, 241)

    c, v, a, n = (matrix(k) for k in ("Close", "Volume", "Turnover", "count"))
    ok = (matrix("ts") == grid).all(1) & (np.isfinite(c) & (c > 0)).all(1)
    for x in (v, a):
        ok &= (np.isfinite(x) & (x >= 0)).all(1) & (x.sum(1) > 0)
    c, v, a, n = (x[ok] for x in (c, v, a, n))

    def blocks(x):
        return np.column_stack((x[:, 0], x[:, 1:].reshape(-1, 48, 5).sum(2)))

    # 排除开收盘竞价。计数和量额不一致只影响计数类信号。
    w, b, m = (x[:, 1:238] for x in (v, a, n))
    valid = (np.isfinite(m) & (m >= 0) & ((m > 0) == (w > 0)) & ((b > 0) == (w > 0))).all(1)
    price = np.divide(b, w, out=np.zeros_like(b, dtype=float), where=w > 0)
    nw = divide((m * price).sum(1), m.sum(1))
    ticket = divide(divide(b.sum(1), w.sum(1)), nw) - 1
    ticket[~valid] = np.nan
    return dict(codes=codes[full][ok].to_numpy(dtype="U9"), close=c[:, ::5], volume=blocks(v),
                amount=blocks(a), ticket=ticket, valid_count=valid)


def read(day):
    path = MINUTES / f"{day:%Y%m%d}.parquet"
    if not path.exists():
        return None
    if not getattr(sys, "_agent_write_guard", None) or STORE.resolve() != STORE or TMP.resolve() != TMP:
        raise RuntimeError("请使用项目专用环境和缓存目录")
    info = path.stat()
    key = ("blocks-v1", VERSION, str(path.resolve()), info.st_size, info.st_mtime_ns)
    dest = STORE / f"{path.stem}_{sha256(repr(key).encode()).hexdigest()[:20]}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            return dict(z)
    with pq.ParquetFile(path, read_dictionary=["symbol"]) as f:
        result = summarize(f.read(columns=[*FIELDS, "count"]), day)
    STORE.mkdir(exist_ok=True)
    temp = TMP / f"blocks_{uuid4().hex}.npz"
    try:
        np.savez(temp, **result)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return result
