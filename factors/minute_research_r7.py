"""第七轮分钟因子。普通入口参见 SPECS，五个首版共用日内分块。"""
from collections import deque

import numpy as np
import pandas as pd

from config import INDUSTRY, ROOT
from factors.minute_blocks_r7 import divide, read
from neutralization import load_industry

SPECS = {
    "m31_v1": ("M31 v1 逆同行异动", 0, ()),
    "m32_v1": ("M32 v1 成交规模与执行价", 0, ()),
    "m33_v1": ("M33 v1 放量后未修复冲击", 0, ()),
    "m34_v1": ("M34 v1 隔夜与日间分歧", 9, ()),
    "m35_v1": ("M35 v1 近期解套压力", 5, ()),
}


def peer(r, labels):
    """每只股票的同期同行均值均剔除股票自身，分钟有效且行业已知。"""
    known = np.isfinite(labels) & (labels > 0)
    g = np.full_like(r, np.nan)
    if known.any():
        _, ids = np.unique(labels[known], return_inverse=True)
        x = r[known]
        n = np.bincount(ids)[ids] - 1
        sums = np.stack([np.bincount(ids, weights=row) for row in x.T], axis=1)
        g[known] = divide(sums[ids] - x, np.where(n >= 5, n, 0)[:, None])
    return g


def unrestored(r, v, horizon=1):
    """同一半日内寻找事件和观察恢复。并列按时间先后，零量不算事件。"""
    x = r[:, :, :-horizon].reshape(len(r), -1)
    vol = v[:, :, :-horizon].reshape(len(r), -1)
    post = sum(r[:, :, j:j+23-horizon] for j in range(1, horizon + 1))
    idx = np.argsort(-vol, axis=1, kind="stable")[:, :5]
    z = np.take_along_axis(x, idx, axis=1)
    y = np.take_along_axis(post.reshape(len(r), -1), idx, axis=1)
    undone = np.maximum(0, -np.sign(z) * y)
    signal = (np.sign(z) * np.maximum(0, np.abs(z) - undone)).mean(1)
    signal[(vol > 0).sum(1) < 5] = np.nan
    return signal


def supply(old, today):
    """五天的成本均折到复权收盘口径，缺日不压缩。"""
    above = np.zeros(len(today))
    total = np.zeros(len(today))
    for cost, vol in old:
        gap = cost / today[:, None] - 1
        above += np.sum(vol, axis=1, where=(gap > 1e-12) & (gap <= .02 + 1e-12))
        above -= np.sum(vol, axis=1, where=(gap < -1e-12) & (gap >= -.02 - 1e-12))
        total += vol.sum(1)
    return np.where(np.isfinite(today) & (today > 0), divide(above, total), np.nan)


def daily_inputs(data, fields, industry=None):
    """按完整日历提取当日信息，可批量预计算。返回的矩阵与 close 同轴。"""
    days, codes = data["close"].axes
    if "peer" in fields and industry is None:
        if INDUSTRY != ROOT / ".agent_runtime/zx_ind1.h5":
            raise RuntimeError("仅允许本地行业快照")
        industry = load_industry(INDUSTRY, days, codes)
    if industry is not None:
        assert industry.index.equals(days) and industry.columns.equals(codes)
    out = {k: np.full((len(days), len(codes)), np.nan) for k in fields}
    old = deque(maxlen=5)
    for i, day in enumerate(days):
        b = read(day)
        if b is None:
            if data["volume_sum"].iloc[i].notna().any():
                raise ValueError(f"{day} 分钟文件缺失与框架不符")
            old.clear()
            continue
        loc = pd.Index(b["codes"]).get_indexer(codes)
        keep = loc >= 0
        j = loc[keep]
        c, v, a = (b[k][j] for k in ("close", "volume", "amount"))
        if not (np.array_equal(keep, data["volume_sum"].iloc[i].notna().to_numpy())
                and np.array_equal(v.sum(1), data["volume_sum"].iloc[i].to_numpy()[keep])
                and np.array_equal(c[:, -1], data["minute_close"].iloc[i].to_numpy()[keep])
                and np.allclose(a.sum(1), data["amount_sum"].iloc[i].to_numpy()[keep], atol=1e-5, rtol=1e-12)):
            raise ValueError(f"{day} 分块和框架不符")
        if "ticket" in fields:
            out["ticket"][i, keep] = b["ticket"][j]
        if "conflict" in fields:
            o = np.log(c[:, 0] / c[:, -1] * data["close"].iloc[i].to_numpy()[keep]
                       / data["preclose"].iloc[i].to_numpy()[keep])
            d = np.log(c[:, -1] / c[:, 0])
            score = np.sign(o) * np.minimum(np.abs(o), np.abs(d)) * (o * d < 0)
            out["conflict"][i, keep] = np.where(v[:, 0] > 0, score, np.nan)
        if ("peer" in fields or "impact" in fields) and len(j):
            r = np.diff(np.log(c[:, 1:].reshape(-1, 2, 24)), axis=2)
            if "peer" in fields:
                x = r.reshape(-1, 46)
                g = peer(x, industry.iloc[i].to_numpy()[keep])
                out["peer"][i, keep] = np.where(np.isfinite(g[:, 0]), (x * (x*g < 0)).sum(1), np.nan)
            if "impact" in fields:
                out["impact"][i, keep] = unrestored(r, v[:, 1:].reshape(-1, 2, 24)[:, :, 1:])
        if "supply" in fields:
            now = data["close"].iloc[i].to_numpy()
            if len(old) == 5:
                out["supply"][i] = supply(old, now)
            cost, vol = (np.full((len(codes), 49), np.nan) for _ in range(2))
            fit = np.isfinite(now[keep]) & ((v > 0) == (a > 0)).all(1)
            rows = np.flatnonzero(keep)[fit]
            cost[rows] = divide(a[fit], v[fit]) * (now[rows] / c[fit, -1])[:, None]
            vol[rows] = v[fit]
            old.append((cost, vol))
        if (i + 1) % 250 == 0:
            print("核对分钟分块", i + 1, "/", len(days), flush=True)
    return {k: pd.DataFrame(x, index=days, columns=codes) for k, x in out.items()}


def _field(data, key):
    name = "r7_" + key
    if name in data:
        return data[name]
    return daily_inputs(data, [key])[key]


def m31_v1(data):
    return _field(data, "peer")


def m32_v1(data):
    return _field(data, "ticket")


def m33_v1(data):
    return _field(data, "impact")


def m34_v1(data):
    return _field(data, "conflict").rolling(10).mean()


def m35_v1(data):
    return _field(data, "supply")


def m32_v2(data):
    """将成交成本差表示为同日对数振幅的比例，保留价差方向。"""
    width = np.log(data["high"] / data["low"])
    return m32_v1(data) / width.where(width > 0)


SPECS["m32_v2"] = ("M32 v2 振幅调整执行价差", 0, ())


def m34_v2(data):
    """每个有效日只记方向。复权换算时小于浮点容差的缺口视为零。"""
    gap = _field(data, "conflict")
    sign = np.sign(gap).mask(gap.abs() <= 1e-12, 0.0)
    return sign.rolling(10).mean()


SPECS["m34_v2"] = ("M34 v2 隔夜分歧净频率", 9, ())


def m32_v3(data):
    """只取新出现的相对执行价差，正常值不含今日。"""
    gap = m32_v1(data)
    return gap - gap.shift(1).rolling(20).mean()


SPECS["m32_v3"] = ("M32 v3 异常执行价差", 20, ())


def m34_v3(data):
    """以同方向频率与幅度的几何平均保留部分幅度信息。"""
    gap = _field(data, "conflict")
    term = np.sign(gap) * np.sqrt(gap.abs())
    return term.mask(gap.abs() <= 1e-12, 0.0).rolling(10).mean()


SPECS["m34_v3"] = ("M34 v3 分歧幅度平方根", 9, ())
