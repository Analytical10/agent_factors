"""按分钟顺序提取日内特征。复用主框架的有效股票日掩码，单独缓存。"""
import sys
from hashlib import sha256
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import CACHE, MINUTES, ROOT
from minute import GRID, VERSION

PATH_VERSION = "path-v1"
PATH_CACHE = CACHE / "minute_path"
TMP = ROOT / ".agent_runtime/tmp"


def _ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def summarize(table, day):
    """每行一只股票。两段交易各 120 分钟，各自作差避免跨午休。"""
    symbols = table["symbol"].combine_chunks().dictionary_encode()
    codes = pd.Index(symbols.dictionary.to_pylist())
    if symbols.null_count or not len(codes) or not codes.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all():
        raise ValueError(f"{day} 股票代码无效")
    ids = symbols.indices.to_numpy()
    ts = table["ts"].to_numpy()
    times = np.datetime64(day.date()) + GRID.astype("timedelta64[m]")
    full = np.bincount(ids) == len(GRID)
    order = slice(None)
    if not (full.all() and (ids[1:] >= ids[:-1]).all()
            and (ts.reshape(-1, len(GRID)) == times).all()):
        rows = np.flatnonzero(full[ids])
        order = rows[np.lexsort((ts[rows], ids[rows]))]

    def matrix(field):
        return table[field].to_numpy()[order].reshape(-1, len(GRID))

    valid = (matrix("ts") == times).all(axis=1)
    c, v, a = (matrix(field) for field in ("Close", "Volume", "Turnover"))
    valid &= (np.isfinite(c) & (c > 0)).all(axis=1)
    for x in (v, a):
        valid &= (np.isfinite(x) & (x >= 0)).all(axis=1) & (x.sum(axis=1) > 0)
    c, v = c[valid].astype(float, copy=False), v[valid].astype(float, copy=False)
    total = v.sum(axis=1)
    parts = c[:, 1:].reshape(-1, 2, 120)
    dv = v[:, 1:].reshape(-1, 2, 120)[:, :, 1:]
    r = np.diff(np.log(parts), axis=2)

    def both(x):
        return x.sum(axis=(1, 2))

    rv = both(r * r)
    x, y = r[:, :, :-1], r[:, :, 1:]
    turnover = both(dv)
    return pd.DataFrame({
        "total": total,
        "last": c[:, -1],
        "early": c[:, 30] / c[:, 0] - 1,
        "middle": c[:, 210] / c[:, 30] - 1,
        "late": c[:, 240] / c[:, 210] - 1,
        "late_share": v[:, 211:].sum(axis=1) / total,
        "tick_flow": _ratio(both(dv * np.sign(r)), turnover),
        "tick_sign": both(np.sign(r)) / 238,
        "semivar": _ratio(both(r * np.abs(r)), rv),
        "rv": rv,
        "continuation": _ratio(both(x * y), np.sqrt(both(x * x) * both(y * y))),
    }, index=codes[full][valid]).reindex(codes)


def _read_day(day):
    path = MINUTES / f"{day:%Y%m%d}.parquet"
    info = path.stat()
    key = (PATH_VERSION, VERSION, str(path.resolve()), info.st_size, info.st_mtime_ns)
    dest = PATH_CACHE / f"{path.stem}_{sha256(repr(key).encode()).hexdigest()[:20]}.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    with pq.ParquetFile(path) as f:
        result = summarize(f.read(columns=["symbol", "ts", "Close", "Volume", "Turnover"]), day)
    PATH_CACHE.mkdir(exist_ok=True, parents=True)
    temp = TMP / f"path_{uuid4().hex}.parquet"
    try:
        result.to_parquet(temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return result


def paths(data, *fields):
    """读取信号历史，按股票代码对齐，并与主框架逐日核对成交股数、末价。"""
    if not getattr(sys, "_agent_write_guard", None) or PATH_CACHE.resolve() != PATH_CACHE:
        raise RuntimeError("请使用研究项目专用环境和缓存路径")
    days, codes = data["close"].axes
    output = [np.full((len(days), len(codes)), np.nan) for _ in fields]
    for i, day in enumerate(days):
        volume = data["volume_sum"].iloc[i].to_numpy()
        if not np.isfinite(volume).any():
            continue
        frame = _read_day(day).reindex(codes)
        if not (np.array_equal(volume, frame["total"].to_numpy(), equal_nan=True)
                and np.array_equal(data["minute_close"].iloc[i].to_numpy(),
                                   frame["last"].to_numpy(), equal_nan=True)):
            raise ValueError(f"{day} 分钟路径与框架数据不一致")
        for array, key in zip(output, fields):
            array[i] = frame[key].to_numpy()
        if (i + 1) % 300 == 0:
            print("分钟路径校验", i + 1, "/", len(days), flush=True)
    return tuple(pd.DataFrame(a, index=days, columns=codes) for a in output)
