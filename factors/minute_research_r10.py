"""第十轮首版。T 收盘可见，缺测不补零，按完整日历计算。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from factors.minute_blocks_r7 import divide
from factors.minute_research_r8 import _day
from market import check_axes

# 名称、预热交易日、附加日线字段
SPECS = {
    "m46_v1": ("M46 v1 价格换算上移", 1, ("raw_close",)),
    "m47_v1": ("M47 v1 旧低两侧", 60, ()),
    "m48_v1": ("M48 v1 市场跟随时差", 0, ()),
    "m49_v1": ("M49 v1 午后波动份额", 0, ()),
    "m50_v1": ("M50 v1 同刻同向再现", 1, ()),
}


def m46_v1(data):
    """R025。只比较换算上移与不变，区间单位为对数基点。"""
    ratio = data["close"] / data["raw_close"]
    d = np.log(ratio).diff() * 10000
    up = d.ge(100) & d.lt(500)
    return up.astype(float).where(up | d.abs().le(0.1))


def m47_v1(data):
    """R018。固定前六十日收盘低点，接近打正分，跌破打负分。"""
    c = data["close"].where(data["volume"].gt(0))
    previous = c.shift(1)
    low = previous.rolling(60, min_periods=60).min()
    distance = np.log(c / low) * 10000
    approaching = (np.log(previous / low) * 10000 >= 20) & (c < previous)
    band = distance.abs().ge(1) & distance.abs().le(75)
    return np.sign(distance).where(approaching & band)


def _corr(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    length = np.sqrt((x*x).sum(axis=1) * (y*y).sum(axis=1))
    return divide((x*y).sum(axis=1), length)


def _measure(c, fields):
    # 每个半日为 24 个五分钟块，只在半日内部做差，不跨午休。
    r = np.diff(np.log(c.reshape(-1, 2, 24)), axis=2)
    out = {}
    if "lag" in fields:
        # 先取全体当日有效股票，再逐股剔除自身。绝不在入池后缩小基准。
        if len(r) < 2:
            out["lag"] = np.full(len(c), np.nan)
        else:
            market = (r.sum(axis=0) - r) / (len(r) - 1)
            def pairs(x):
                return x.reshape(-1, 44)
            after = _corr(pairs(r[:, :, 1:]), pairs(market[:, :, :-1]))
            before = _corr(pairs(r[:, :, :-1]), pairs(market[:, :, 1:]))
            out["lag"] = after - before
    if "pm" in fields:
        rv = (r*r).sum(axis=2)
        out["pm"] = divide(rv[:, 1], rv.sum(axis=1))
    return r.reshape(-1, 46), out


def _echo(today, previous):
    # 每个位置只取两日共同的同向部分，零变化及反向为零。
    same = today * previous > 0
    common = np.sign(today) * np.minimum(np.abs(today), np.abs(previous))
    return np.where(same, common, 0.).sum(axis=1)


def daily_inputs(data, fields=("lag", "pm", "echo"), workers=3):
    """复用已校验的 241 分钟汇总，按日核对代码、末价与成交量额。"""
    days, codes = data["close"].axes
    check_axes(data["close"], *(data[k] for k in ("volume_sum", "amount_sum", "minute_close")))
    out = {k: np.full((len(days), len(codes)), np.nan) for k in fields}
    previous = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for i in range(len(days)):
            while len(queue) < workers*2 and i+len(queue) < len(days):
                queue.append(pool.submit(_day, data, i+len(queue)))
            block = queue.popleft().result()
            if block is None:
                previous = None
                continue
            rows, close, _, _ = block
            r, values = _measure(close, fields)
            for key, v in values.items():
                out[key][i, rows] = v
            if "echo" in fields:
                if previous is not None:
                    prev = previous[rows]
                    valid = np.isfinite(prev).all(axis=1)
                    out["echo"][i, rows[valid]] = _echo(r[valid], prev[valid])
                previous = np.full((len(codes), 46), np.nan)
                previous[rows] = r
    return {k: pd.DataFrame(v, index=days, columns=codes) for k, v in out.items()}


def _get(data, key):
    if "r10_" + key in data:
        result = data["r10_" + key]
        check_axes(data["close"], result)
        return result
    return daily_inputs(data, (key,))[key]


def m48_v1(data):
    return _get(data, "lag")


def m49_v1(data):
    return _get(data, "pm")


def m50_v1(data):
    return _get(data, "echo")
