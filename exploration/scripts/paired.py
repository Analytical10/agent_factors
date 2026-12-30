"""事件与对照逐对比较。按事件日删一、按月份删一及股票内方向检查。"""
import numpy as np
import pandas as pd


def panel(data):
    dates, codes = data.eligible.axes
    assert (dates.is_unique and dates.is_monotonic_increasing and codes.is_unique
            and dates[0] >= pd.Timestamp("2019-01-01") and dates[-1] <= pd.Timestamp("2023-12-31"))
    assert all(v.index.equals(dates) and v.columns.equals(codes) for v in data.daily.values())
    print("pool", dates[0].date(), dates[-1].date(), len(dates), len(codes),
          int(data.eligible.to_numpy().sum()), flush=True)


def shape(mask):
    return f"{mask.to_numpy().sum()}/{mask.any().sum()}/{mask.any(axis=1).sum()}"


def paired(dates, stocks, a, b, name, *, scale=100, annual=True):
    """日期、股票按事件端统计，配对观测等权；月块误差仅为依赖性诊断。"""
    dates = pd.DatetimeIndex(dates)
    a, b = np.asarray(a, float)*scale, np.asarray(b, float)*scale
    ok = np.isfinite(a) & np.isfinite(b)
    print(name, "n/code/day", len(a), len(pd.unique(np.asarray(stocks))), dates.nunique(),
          "missing", (~ok).sum())
    if not ok.any():
        return
    t, s, a, b = dates[ok], np.asarray(stocks)[ok], a[ok], b[ok]
    v = pd.DataFrame({"x":a, "y":b, "d":a-b, "s":s}, index=t)
    def line(lbl, q):
        print(lbl, len(q), q.s.nunique(), q.index.nunique(),
              *[round(float(q[c].mean()), 5) for c in "xyd"])
    line("all", v)
    if annual:
        for yr, q in v.groupby(t.year):
            line(yr, q)
    z = v.groupby("s").d.agg(["mean","size"])
    z = z[z["size"] >= 10]
    print("stock10 pos/zero/n", (z["mean"]>0).sum(), (z["mean"]==0).sum(), len(z),
          "mean", round(z["mean"].mean(), 5))
    for label, group in [("day", t), ("month", t.to_period("M"))]:
        counts = v.groupby(group).d.agg(["sum", "size"])
        if len(counts) < 2:
            continue
        leave = ((a-b).sum()-counts["sum"])/(len(v)-counts["size"])
        se = np.sqrt((len(leave)-1)*np.mean((leave-leave.mean())**2))
        print(label, len(leave), "maxN", counts["size"].max(), "leave range,JKse",
              *np.round([leave.min(),leave.max(),se], 5))
