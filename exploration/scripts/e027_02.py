"""E027 深入 1. 交错的其他交易日，直接在同行之间配对。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e027_01 import minute_pairs,candidates,check


def run(d):
    panel(d)
    # 未成交位置计算两项不可用对数之差时会得到 NaN，一律在求和前排除。
    with np.errstate(invalid="ignore"):
        m = minute_pairs(d,np.arange(2,len(d.eligible),4))
    nz = (m["n"]>0).to_numpy()
    for key,f in m.items():
        assert np.isfinite(f.to_numpy()[nz]).all(), key
    diff = (m["amt_diff"]-m["cnt_diff"]-m["size_diff"]).abs()
    print("finite, max abs error",nz.sum(),diff.to_numpy()[nz].max())
    assert diff.to_numpy()[nz].max()<1e-8
    a,b,fs = candidates(d,m)
    print("unrestricted")
    check(d,match(a,b,fs,1),m,fs)
    print("same sector required")
    check(d,match(a,b,fs,1,equal=d.daily["industry"]),m,fs)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
