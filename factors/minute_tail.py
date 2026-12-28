"""尾盘短窗口共用同一组起始价。全天有效性沿用 minute.aggregate 的 minute_close。"""
import sys
from hashlib import sha256
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import CACHE, MINUTES, ROOT
from minute import GRID, VERSION

TAIL_CACHE = CACHE / "minute_tail"
TMP = ROOT / ".agent_runtime/tmp"
WINDOWS = (10, 5)


def _select_prices(table, day):
    # 按分钟标签取价，乱序时仍有效。重复记录所在股票日由主框架置空。
    ts = table["ts"].to_numpy()
    end = np.datetime64(day.date()) + np.timedelta64(int(GRID[-1]), "m")
    prices = {}
    for minutes in (*WINDOWS, 0):
        pos = np.flatnonzero(ts == end - np.timedelta64(minutes, "m"))
        rows = table.select(["symbol", "Close"]).take(pos)
        values = pd.Series(rows["Close"].to_numpy(), index=rows["symbol"].to_numpy(), dtype=float)
        prices[str(minutes)] = values[~values.index.duplicated(keep=False)]
    return pd.DataFrame(prices)


def read_tail_prices(day):
    """两窗口共用一个逐日缓存，另保留末价用于交叉核对。"""
    if not getattr(sys, "_agent_write_guard", None) or TAIL_CACHE.resolve() != TAIL_CACHE or TMP.resolve() != TMP:
        raise RuntimeError("请在项目专用环境内使用本地缓存")
    path = MINUTES / f"{day:%Y%m%d}.parquet"
    info = path.stat()
    key = ("tail-v1", WINDOWS, VERSION, str(path.resolve()), info.st_size, info.st_mtime_ns)
    dest = TAIL_CACHE / f"{path.stem}_{sha256(repr(key).encode()).hexdigest()[:20]}.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    with pq.ParquetFile(path, read_dictionary=["symbol"]) as f:
        prices = _select_prices(f.read(columns=["ts", "symbol", "Close"]), day)
    TAIL_CACHE.mkdir(exist_ok=True, parents=True)
    temp = TMP / f"tail_{uuid4().hex}.parquet"
    try:
        prices.to_parquet(temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return prices


def tail_return(data, minutes):
    """收盘减去指定分钟数定位起始价，含收盘竞价，无历史预热。"""
    if minutes not in WINDOWS:
        raise ValueError(f"仅支持尾盘 {WINDOWS} 分钟")
    last = data["minute_close"]
    start = np.full(last.shape, np.nan)
    for i, day in enumerate(last.index):
        close = last.iloc[i].to_numpy()
        valid = np.isfinite(close)
        if not valid.any():
            continue
        prices = read_tail_prices(day).reindex(last.columns[valid])
        base = prices[str(minutes)].to_numpy()
        if (not np.array_equal(prices["0"].to_numpy(), close[valid])
                or not np.isfinite(base).all() or (base <= 0).any()):
            raise ValueError(f"{day} 尾盘取价与分钟框架不一致")
        start[i, valid] = base
    return last / start - 1
