"""第三轮补充分钟统计。按交易日缓存，使用时与原框架核对股数和末价。"""
from hashlib import sha256
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import CACHE, MINUTES, ROOT
from minute import FIELDS, GRID, VERSION


SEGMENT_VERSION = "segments-v1"
SEGMENTS = CACHE / "minute_segments_r3"
TMP = ROOT / ".agent_runtime/tmp"


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)


def summarize_segments(table, day):
    """241 根判定完整性和成交量中位数。方向只在同一交易时段内计算。"""
    symbols = table["symbol"].combine_chunks().dictionary_encode()
    codes = pd.Index(symbols.dictionary.to_pylist())
    if symbols.null_count or not len(codes) or not codes.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all():
        raise ValueError(f"{day} 分钟证券代码无效")
    ids = symbols.indices.to_numpy()
    ts = table["ts"].to_numpy()
    times = np.datetime64(day.date()) + GRID.astype("timedelta64[m]")
    full = np.bincount(ids) == len(GRID)
    order = slice(None)
    if not (full.all() and (ids[1:] >= ids[:-1]).all()
            and (ts.reshape(-1, len(GRID)) == times).all()):
        rows = np.flatnonzero(full[ids])
        order = rows[np.lexsort((ts[rows], ids[rows]))]

    def matrix(key):
        return table[key].to_numpy()[order].reshape(-1, len(GRID))

    c, v, a = (matrix(k) for k in ("Close", "Volume", "Turnover"))
    valid = (matrix("ts") == times).all(axis=1)
    valid &= (np.isfinite(c) & (c > 0)).all(axis=1)
    for x in (v, a):
        valid &= (np.isfinite(x) & (x >= 0)).all(axis=1) & (x.sum(axis=1) > 0)
    c, v, a = (x[valid].astype(float, copy=False) for x in (c, v, a))
    # 索引 210 为 14:29，237 为 14:56，240 为 14:59。
    pre_volume = v[:, 211:238].sum(axis=1)
    call_volume = v[:, 238:].sum(axis=1)
    total = v.sum(axis=1)
    prices = c[:, 1:].reshape(-1, 2, 120)
    direction = np.sign(np.diff(prices, axis=2))
    trades = v[:, 1:].reshape(-1, 2, 120)[:, :, 1:]
    large = trades > np.median(v, axis=1)[:, None, None]
    major = np.where(large, trades, 0.0)
    minor = np.where(large, 0.0, trades)

    def both(x):
        return x.sum(axis=(1, 2))

    return pd.DataFrame({
        "total": total,
        "last": c[:, -1],
        "late": c[:, 240] / c[:, 210] - 1,
        "pre": c[:, 237] / c[:, 210] - 1,
        "call": c[:, 240] / c[:, 237] - 1,
        "pre_volume": pre_volume,
        "call_volume": call_volume,
        "pre_amount": a[:, 211:238].sum(axis=1),
        "major_flow": _ratio(both(major * direction), both(major)),
        "minor_flow": _ratio(both(minor * direction), both(minor)),
        "major_share": _ratio(both(major), both(trades)),
    }, index=codes[full][valid]).reindex(codes)


def read_segments(day):
    """单个交易日的分钟统计，缓存键沿用原行情版本与文件信息。"""
    if not getattr(sys, "_agent_write_guard", None) or SEGMENTS.resolve() != SEGMENTS or TMP.resolve() != TMP:
        raise RuntimeError("请在项目专用环境内使用本地缓存")
    path = MINUTES / f"{day:%Y%m%d}.parquet"
    info = path.stat()
    key = (SEGMENT_VERSION, VERSION, str(path.resolve()), info.st_size, info.st_mtime_ns)
    dest = SEGMENTS / f"{path.stem}_{sha256(repr(key).encode()).hexdigest()[:20]}.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    with pq.ParquetFile(path) as f:
        frame = summarize_segments(f.read(columns=FIELDS), day)
    SEGMENTS.mkdir(parents=True, exist_ok=True)
    temp = TMP / f"segments_{uuid4().hex}.parquet"
    try:
        frame.to_parquet(temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return frame


def segments(data, *fields):
    days, codes = data["close"].axes
    arrays = [np.full((len(days), len(codes)), np.nan) for _ in fields]
    for i, day in enumerate(days):
        volume = data["volume_sum"].iloc[i].to_numpy()
        if not np.isfinite(volume).any():
            continue
        frame = read_segments(day).reindex(codes)
        if not (np.array_equal(volume, frame["total"].to_numpy(), equal_nan=True)
                and np.array_equal(data["minute_close"].iloc[i].to_numpy(),
                                   frame["last"].to_numpy(), equal_nan=True)):
            raise ValueError(f"{day} 分钟成交或末价与框架不一致")
        for array, key in zip(arrays, fields):
            array[i] = frame[key].to_numpy()
        if (i + 1) % 300 == 0:
            print("分钟分段校验", i + 1, "/", len(days), flush=True)
    return tuple(pd.DataFrame(x, index=days, columns=codes) for x in arrays)
