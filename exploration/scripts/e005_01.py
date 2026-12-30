"""E005. 整五分钟起点与两邻分钟的量额份额。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def groups(grid):
    h = grid.hour*60+grid.minute
    assert len(grid)==241 and (h[1:121]==np.arange(570,690)).all() and (h[121:]==np.arange(780,900)).all()
    middle = ((h>=580)&(h<=680))|((h>=790)&(h<=890))
    for label,selector in (("hour",h%60==0),("half",h%60==30),("quarter",h%30==15),
                           ("five",(h%5==0)&(h%15!=0))):
        yield label,np.flatnonzero(middle&selector)


def share(x,idx):
    # 无成交但口径有效的一分钟计零，三分钟全零则无分母。
    window = x[idx[:,None]+np.arange(-1,2)]
    total = window.sum(axis=1)
    valid = (np.isfinite(window)&(window>=0)).all(axis=1)&(total>0)
    s = window[:,1,:]/np.where(valid,total,np.nan)
    n = valid.sum(axis=0)
    avg = np.nansum(s,axis=0)/np.where(n>0,n,np.nan)
    return avg,n


def run(d):
    panel(d)
    days = d.eligible.index[4::5]
    rows,missing,bad = [],[],0
    print("date sample",len(days),flush=True)
    for no,t in enumerate(days):
        try:
            bars = d.minutes(t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        codes = bars["close"].columns
        y,v,a = [bars[k].to_numpy(float) for k in ("close","volume","amount")]
        bad += int(np.isnan(y).all(axis=0).sum())
        for label,idx in groups(bars["amount"].index):
            mid,n = share(a,idx)
            vol,m = share(v,idx)
            rows.append(pd.DataFrame({"t":t,"s":codes,"g":label,"slots":len(idx),"n":n,"m":m,
                                      "amt":mid,"vol":vol}))
        if no==0 or (no+1)%60==0:
            print("read",no+1,t.date(),bad,flush=True)
    print("missing",missing,"bad",bad)
    frame = pd.concat(rows,ignore_index=True)
    for label,q in frame.groupby("g",sort=False):
        print(label,"slots amt vol",q.slots.sum(),q.n.sum(),q.m.sum())
        for name in ("amt","vol"):
            x = q[name]
            paired(q.t,q.s,x,(1-x)/2,label+" "+name,annual=name=="amt")


if __name__=="__main__":
    run(load())
