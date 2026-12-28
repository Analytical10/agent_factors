"""第八轮。复用逐日验证过的 09:25 与 48 个五分钟块，按完整日历计算。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from factors.minute_blocks_r7 import divide, read
from market import check_axes

SPECS = {
    "m36_v1": ("M36 v1 涨跌后的跟随成交", 0, ()),
    "m37_v1": ("M37 v1 市场下行成交需求", 4, ()),
    "m38_v1": ("M38 v1 定时交易复现", 21, ()),
    "m39_v1": ("M39 v1 极值出现次序", 0, ()),
    "m40_v1": ("M40 v1 块末执行价差", 0, ()),
    "m36_v2": ("M36 v2 跟随成交方向一致性", 0, ()),
    "m36_v3": ("M36 v3 扣除同钟点常态的跟随成交", 20, ()),
    "m36_v4": ("M36 v4 五日跟随成交", 4, ()),
    "m36_v5": ("M36 v5 递减加权跟随成交", 4, ()),
    "m36_v6": ("M36 v6 放量跟随成交", 4, ()),
    "m40_v2": ("M40 v2 块末执行价差净频率", 0, ()),
    "m40_v3": ("M40 v3 半小时执行价差", 0, ()),
    "m40_v4": ("M40 v4 滚动半小时执行价差", 0, ()),
    "m40_v5": ("M40 v5 段末五分钟均价偏离", 0, ()),
    "m40_v6": ("M40 v6 剔除半日末段的执行价差", 0, ()),
}


def _day(data, i):
    """完整分钟股票日与日线代码对齐，交叉核对成交量、成交额和末价。"""
    date = data["close"].index[i]
    codes = data["close"].columns
    b = read(date)
    if b is None:
        if data["volume_sum"].iloc[i].notna().any():
            raise ValueError(f"{date} 分钟缺失不一致")
        return None
    loc = pd.Index(b["codes"]).get_indexer(codes)
    rows = np.flatnonzero(loc >= 0)
    j = loc[rows]
    c, v, a = (b[k][j] for k in ("close", "volume", "amount"))
    if not (np.array_equal(loc >= 0, data["volume_sum"].iloc[i].notna().to_numpy())
            and np.array_equal(c[:, -1], data["minute_close"].iloc[i].to_numpy()[rows])
            and np.array_equal(v.sum(1), data["volume_sum"].iloc[i].to_numpy()[rows])
            and np.allclose(a.sum(1), data["amount_sum"].iloc[i].to_numpy()[rows],
                            atol=1e-5, rtol=1e-12)):
        raise ValueError(f"{date} 分钟分块与框架不一致")
    return rows, c[:, 1:], v[:, 1:], a[:, 1:]


def _average(x, mask):
    return divide(np.sum(x, axis=1, where=mask), mask.sum(axis=1))


def _time(c, high):
    extreme = (np.max if high else np.min)(c, axis=1, keepdims=True)
    at = c == extreme
    return (at * np.arange(c.shape[1])).sum(1) / at.sum(1)


def _market_mean(r):
    # 以整个有效市场为参照。逐股移去自己的五分钟对数收益。
    if len(r) < 2:
        return np.full_like(r, np.nan)
    return (r.sum(0) - r) / (len(r) - 1)


def _signals(c, v, a, wanted):
    out = {}
    if {"follow", "selling", "expansion"}.intersection(wanted):
        r = np.diff(np.log(c.reshape(-1, 2, 24)), axis=2)
        vol = v.reshape(-1, 2, 24)
        if "follow" in wanted or "expansion" in wanted:
            before, after = vol[:, :, :-2], vol[:, :, 2:]
            d = divide(after - before, after + before)
            for k in ("follow", "expansion"):
                if k in wanted:
                    change = d if k == "follow" else np.maximum(d, 0)
                    z = (r[:, :, :-1] * change).reshape(-1, 44)
                    out[k] = _average(z, np.isfinite(z))
        if "selling" in wanted:
            market = _market_mean(r).reshape(-1, 46)
            size = vol[:, :, 1:].reshape(-1, 46)
            down = _average(size, market < 0)
            up = _average(size, market > 0)
            out["selling"] = divide(down - up, down + up)
    if "extreme" in wanted:
        out["extreme"] = (_time(c, True) - _time(c, False)) / 47
    if "mark" in wanted:
        ok = (v > 0) & (a > 0)
        offset = np.log(divide(c*v, np.where(ok, a, 0)))
        price = _average(offset, ok)
        price[((v > 0) != (a > 0)).any(1)] = np.nan
        out["mark"] = price
    if "alignment" in wanted:
        r = np.diff(np.log(c.reshape(-1, 2, 24)), axis=2)[:, :, :-1]
        vol = v.reshape(-1, 2, 24)
        before, after = vol[:, :, :-2], vol[:, :, 2:]
        d = divide(after - before, after + before)
        valid = np.isfinite(d)
        x, y = np.where(valid, r, 0), np.where(valid, d, 0)
        length = np.sqrt((x*x).sum((1, 2)) * (y*y).sum((1, 2)))
        out["alignment"] = divide((x*y).sum((1, 2)), length)
    if "frequency" in wanted:
        ok = (v > 0) & (a > 0)
        # 只容忍金额加总与乘法的浮点舍入误差，平价记 0。
        diff = c * v - a
        signs = np.where(np.abs(diff) <= 1e-12 * a, 0, np.sign(diff))
        frequency = _average(signs, ok)
        frequency[((v > 0) != (a > 0)).any(1)] = np.nan
        out["frequency"] = frequency
    if {"halfhour", "interior"}.intersection(wanted):
        # 每段六个五分钟块，午间休市不跨段。
        qty = v.reshape(-1, 8, 6).sum(2)
        amount = a.reshape(-1, 8, 6).sum(2)
        ok = (qty > 0) & (amount > 0)
        gap = np.log(divide(c[:, 5::6] * qty, np.where(ok, amount, 0)))
        for k in ("halfhour", "interior"):
            if k in wanted:
                # 对照版同时排除两个半日的最后半小时。
                mask = ok if k == "halfhour" else ok & (np.arange(8) % 4 != 3)
                value = _average(gap, mask)
                value[((v > 0) != (a > 0)).any(1)] = np.nan
                out[k] = value
    if "sliding" in wanted:
        def rolling_sum(x):
            sessions = x.reshape(-1, 2, 24)
            return np.lib.stride_tricks.sliding_window_view(
                sessions, 6, axis=2).sum(-1).reshape(-1, 38)

        qty, amount = rolling_sum(v), rolling_sum(a)
        end = c.reshape(-1, 2, 24)[:, :, 5:].reshape(-1, 38)
        ok = (qty > 0) & (amount > 0)
        gap = np.log(divide(end * qty, np.where(ok, amount, 0)))
        value = _average(gap, ok)
        value[((v > 0) != (a > 0)).any(1)] = np.nan
        out["sliding"] = value
    if "mean_end" in wanted:
        qty = v.reshape(-1, 8, 6).sum(2)
        amount = a.reshape(-1, 8, 6).sum(2)
        end_vwap = divide(a[:, 5::6], v[:, 5::6])
        ok = (qty > 0) & (amount > 0) & (end_vwap > 0)
        gap = np.log(divide(end_vwap * qty, np.where(ok, amount, 0)))
        value = _average(gap, ok)
        value[((v > 0) != (a > 0)).any(1)] = np.nan
        out["mean_end"] = value
    return out


def _recurrence(today, yesterday):
    def center(x):
        return x - x.mean(1, keepdims=True)
    x, y = center(today), center(yesterday)
    den = np.sqrt((x*x).sum(1) * (y*y).sum(1))
    return divide((x*y).sum(1), np.where(den > 1e-24, den, 0))


class _Clock:
    """各个五分钟位置单独跟踪成交量前后差，历史只包含截至昨日的 20 个交易日。"""

    def __init__(self, n):
        self.buf = deque()
        self.total = np.zeros((n, 44))
        self.valid = np.zeros((n, 44), dtype=np.int16)

    def observe(self, rows, c, v):
        vol = v.reshape(-1, 2, 24)
        before, after = vol[:, :, :-2], vol[:, :, 2:]
        d = divide(after - before, after + before).reshape(-1, 44)
        r = np.diff(np.log(c.reshape(-1, 2, 24)), axis=2)[:, :, :-1].reshape(-1, 44)
        surprise = d - self.total[rows] / 20
        result = _average(r * surprise, (self.valid[rows] == 20) & np.isfinite(d))

        if len(self.buf) == 20:
            old, mask = self.buf.popleft()
            self.total -= old
            self.valid -= mask
        incoming = np.zeros_like(self.total)
        mask = np.zeros_like(self.valid, dtype=bool)
        mask[rows] = np.isfinite(d)
        incoming[rows] = np.where(mask[rows], d, 0)
        self.total += incoming
        self.valid += mask
        self.buf.append((incoming, mask))
        return result


def daily_inputs(data, fields, *, workers=1):
    days, codes = data["close"].axes
    check_axes(data["close"], *(data[k] for k in ("volume_sum", "amount_sum", "minute_close")))
    out = {k: np.full((len(days), len(codes)), np.nan) for k in fields}
    buf = deque()
    sums = np.zeros((len(codes), 48))
    counts = np.zeros(len(codes), dtype=np.int16)
    prev = None
    clock = _Clock(len(codes)) if "clock" in fields else None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for i in range(len(days)):
            # 限制预读队列，仅按日期顺序更新历史窗口。
            while len(queue) < workers*2 and i+len(queue) < len(days):
                queue.append(pool.submit(_day, data, i+len(queue)))
            block = queue.popleft().result()
            if block is None:
                buf.clear()
                sums.fill(0)
                counts.fill(0)
                prev = None
                if clock is not None:
                    clock = _Clock(len(codes))
                continue
            rows, c, v, a = block
            for k, values in _signals(c, v, a, fields).items():
                out[k][i, rows] = values
            if clock is not None:
                out["clock"][i, rows] = clock.observe(rows, c, v)
            if "repeat" in fields:
                share = np.full_like(sums, np.nan)
                share[rows] = divide(v, v.sum(1, keepdims=True))
                delta = share - sums/20
                delta[counts != 20] = np.nan
                if prev is not None:
                    out["repeat"][i] = _recurrence(delta, prev)
                prev = delta
                valid = np.isfinite(share[:, 0])
                if len(buf) == 20:
                    old, mask = buf.popleft()
                    sums[mask] -= old[mask]
                    counts[mask] -= 1
                sums[valid] += share[valid]
                counts[valid] += 1
                buf.append((share, valid))
            if (i+1) % 400 == 0:
                print("已核验分钟日", i+1, flush=True)
    return {k: pd.DataFrame(x, index=days, columns=codes) for k, x in out.items()}


def _get(data, field):
    k = "r8_" + field
    if k in data:
        return data[k]
    return daily_inputs(data, (field,))[field]


def m36_v1(data):
    return _get(data, "follow")


def m37_v1(data):
    return _get(data, "selling").rolling(5).mean()


def m38_v1(data):
    return _get(data, "repeat")


def m39_v1(data):
    return _get(data, "extreme")


def m40_v1(data):
    return _get(data, "mark")


def m36_v2(data):
    return _get(data, "alignment")


def m36_v3(data):
    return _get(data, "clock")


def m36_v4(data):
    return m36_v1(data).rolling(5, min_periods=5).mean()


def _decay(x):
    weights = (16, 8, 4, 2, 1)
    return sum(x.shift(i) * w for i, w in enumerate(weights)) / sum(weights)


def m36_v5(data):
    return _decay(m36_v1(data))


def m36_v6(data):
    return _decay(_get(data, "expansion"))


def m40_v2(data):
    return _get(data, "frequency")


def m40_v3(data):
    return _get(data, "halfhour")


def m40_v4(data):
    return _get(data, "sliding")


def m40_v5(data):
    return _get(data, "mean_end")


def m40_v6(data):
    return _get(data, "interior")
