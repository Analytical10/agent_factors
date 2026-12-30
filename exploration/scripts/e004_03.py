"""E004 深入 2. 分段五分钟收盘波动与次日振幅、相对成交。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e004_01 import inputs, choose, observe


def five_minute(d, day):
    bars = d.minutes(day)
    grid = bars["close"].index
    expected = pd.DatetimeIndex([day+pd.Timedelta("9h25m")])
    for start in ("9h30m","13h"):
        expected = expected.append(pd.date_range(day+pd.Timedelta(start),periods=120,freq="min"))
    assert grid.equals(expected)
    y,v,a = (bars[k].to_numpy(float) for k in ("close","volume","amount"))
    good = np.isfinite(y)&(y>0)&np.isfinite(v)&(v>0)&np.isfinite(a)&(a>0)
    ok = np.ones(y.shape[1],bool)
    var = np.zeros(y.shape[1])
    for start in (1,121):
        indices = np.arange(start+4,start+120,5)
        ok &= good[indices].all(axis=0)
        r = np.diff(np.log(np.where(good[indices],y[indices],np.nan)),axis=0)
        var += (r*r).sum(axis=0)
    out = pd.Series(np.sqrt(var),index=bars["close"].columns)
    return out.where(ok&(out>0)),int(np.isnan(y).all(axis=0).sum())


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    a,b,fs = inputs(d)
    ix,u,v = choose(a,b,fs)
    sub = ix%5==2
    ix,u,v = ix[sub],u[sub],v[sub]
    print("scheduled, with pairs, pairs",len(days[2::5]),len(np.unique(ix)),len(ix),flush=True)
    rv = np.full(d.eligible.shape,np.nan)
    missing, total, bad, ok = [],0,0,0
    for no,i in enumerate(np.unique(ix)):
        try:
            x,invalid = five_minute(d,days[i])
        except FileNotFoundError:
            missing.append(str(days[i].date()))
            continue
        total += len(x)
        bad += invalid
        ok += x.notna().sum()
        rv[i] = x.reindex(codes).to_numpy()
        if no==0 or (no+1)%30==0:
            print("read",no+1,days[i].date(),total,bad,ok,flush=True)
    print("file gaps",missing,"read cells/bad/usable",total,bad,ok)
    p,q = rv[ix,u],rv[ix,v]
    good = np.isfinite(p)&np.isfinite(q)
    print("own rv",np.isfinite(p).sum(),np.isfinite(q).sum())
    paired(days[ix],codes[u],p,q,"RV bp",scale=10000)
    ratio = np.log(p/q)
    for key,mask in (("complete",good),("close",abs(ratio)<=.10)):
        print(key,mask.sum(),np.nanmean(ratio[mask]),flush=True)
        observe(d,ix[mask],u[mask],v[mask])


if __name__=="__main__":
    run(load())
