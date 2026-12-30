"""E019 基本验证的数据完整性核查。仅核资格，不再估计已观测结果。"""
import numpy as np
from exploration.data import load
from .paired import panel


def run(d):
    panel(d)
    zero = np.zeros(120,int)
    bad = np.zeros(120,int)
    total = valid = 0
    for t in d.eligible.index[::5]:
        bars = d.minutes(t)
        tm = bars["close"].index[121:].strftime("%H:%M")
        assert len(tm)==120 and tm[0]=="13:00" and tm[-1]=="14:59"
        y,v,a = [bars[k].to_numpy(float)[121:] for k in ("close","volume","amount")]
        grid = (y>0)&np.isfinite(y)&(abs(y*100-np.rint(y*100))<=.02)
        zero += ((v==0)&(a==0)).sum(axis=1)
        bad += (~grid).sum(axis=1)
        total += y.shape[1]
        valid += ((v>0)&(a>0)&grid).all(axis=0).sum()
    print("pm n complete",total,valid)
    for k in np.argsort(-zero)[:10]:
        print(tm[k],int(zero[k]),int(bad[k]))
    print("all non-trading",list(tm[zero==total]))


if __name__=="__main__":
    run(load())
