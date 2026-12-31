"""E041 深入 2 覆盖核对。只定位日线资格已不足的事件日。"""
import numpy as np
from exploration.data import load
from .e041_01 import aligned


def run(d):
    ready = aligned(d)[2]
    codes = d.eligible.columns
    even = np.array([int(c[5])%2==0 for c in codes])
    days = list(range(4,len(ready),4))
    assert int(ready[days].sum())==233798
    for k in days:
        cnt = [int((ready[k]&g).sum()) for g in (even,~even)]
        if min(cnt)<250:
            print("below 250 before intraday checks",d.eligible.index[k].date(),
                  int(d.eligible.iloc[k].sum()),int(ready[k].sum()),cnt)


if __name__=="__main__":
    run(load(raw=True))
