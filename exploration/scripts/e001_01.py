"""E001 v1. 跳空与同开盘等对数距离的两侧触及。"""
import numpy as np
from exploration.data import load
from .paired import paired, panel, shape


def events(d):
    p = d.daily
    positive = lambda v: v.where((v > 0) & np.isfinite(v)).astype(float)
    o, h, l, c, pre = [positive(p[k]) for k in ("open","high","low","close","preclose")]
    amplitude = np.log(h/l).where(h >= l).shift().rolling(20).mean()
    gap = np.log(o/pre)
    ready = d.eligible & d.eligible.shift(fill_value=False) & (amplitude>0) & gap.notna()
    selected = ready & (gap.abs()>=0.5*amplitude) & (gap.abs()<amplitude)
    valid = (h>=o) & (h>=c) & (l<=o) & (l<=c)
    print("ready", shape(ready), "events", shape(selected), "invalid", shape(selected & ~valid))
    return selected, valid, gap, amplitude, (o, h, l, c, pre)


def run(d):
    panel(d)
    selected, valid, gap, _, (o,h,l,c,pre) = events(d)
    for sign in (1,-1):
        mask = selected & (sign*gap>0)
        print("sign", sign, shape(mask), "lost", shape(mask & ~valid))
        ii,jj = np.where(mask & valid)
        t, s = mask.index[ii], mask.columns[jj]
        og, hi, lo, cl, pc = (f.to_numpy()[ii,jj] for f in (o,h,l,c,pre))
        m = og**2 / pc
        toward = lo<=pc if sign>0 else hi>=pc
        away = hi>=m if sign>0 else lo<=m
        print("both neither", (toward & away).sum(), (~toward & ~away).sum(),
              "at preclose", ((lo if sign>0 else hi)==pc).sum())
        paired(t, s, toward, away, "touch")
        paired(t, s, sign*(pc-cl)>=0, sign*(cl-m)>=0, "at close")


if __name__ == "__main__":
    run(load())
