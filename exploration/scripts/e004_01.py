"""E004. 当日实体长短与次日振幅、跳空及相对成交。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired, panel
from .e002_01 import relative


def choose(is_a, is_b, features):
    # 全日候选配对按标准化距离和由小到大；行列均沿固定代码序。
    available = np.ones(is_a.shape[1],bool)
    pairs = []
    for ix in range(len(is_a)):
        a = np.flatnonzero(is_a[ix]&available)
        b = np.flatnonzero(is_b[ix]&available)
        available[:] = True
        if not len(a) or not len(b):
            continue
        cost = np.zeros((len(a),len(b)))
        for x,width in features:
            loss = abs(x[ix,a,None]-x[ix,b])/width
            cost += np.where(loss<=1,loss,np.inf)
        m,n = np.where(np.isfinite(cost))
        for k in np.argsort(cost[m,n],kind="stable"):
            u,v = a[m[k]], b[n[k]]
            if available[u] and available[v]:
                available[u] = available[v] = False
                pairs.append((ix,u,v))
    return np.array(pairs,dtype=int).T


def describe(d,ix,u,v):
    days, codes = d.eligible.axes
    t = days[ix]
    print("pairs",len(ix),codes[u].nunique(),codes[v].nunique(),t.nunique(),
          "last",sum(ix==len(days)-1))
    assert np.all(u!=v)
    return t,codes[u]


def inputs(d):
    o,h,l,c = [d.daily[k].astype(float) for k in ("open","high","low","close")]
    R = np.log(h/l).where((l>0)&(h>l)&(h>=o)&(h>=c)&(l<=o)&(l<=c))
    A = R.shift().rolling(20).mean()
    body = np.log(c/o).abs()/R
    amt = relative(d.daily["amount"])
    ready = (A>0) & np.isfinite(amt) & np.isfinite(body)
    short,long = [m.to_numpy() for m in (ready&(body<=.20),ready&(body>=.80))]
    print("base",ready.to_numpy().sum(),"short/long",short.sum(),long.sum())
    fs = [(np.log(R.to_numpy()),.10),(np.log(A.to_numpy()),.10),(amt.to_numpy(),.25)]
    return short,long,fs


def observe(d,ix,u,v):
    h,l,o,p = [d.after(k,1).to_numpy(float) for k in ("high","low","open","preclose")]
    amp = np.log(h/l)*10000
    gap = abs(np.log(o/p))*10000
    amount = relative(d.daily["amount"]).shift(-1).to_numpy()*100
    t,stocks = describe(d,ix,u,v)
    for key,f in [("range_bp",amp),("gap_bp",gap),("relative_amount",amount)]:
        x,y = f[ix,u],f[ix,v]
        ok = np.isfinite(x)&np.isfinite(y)
        print(key,"own N/means",np.isfinite(x).sum(),np.isfinite(y).sum(),np.nanmean(x),np.nanmean(y),
              "paired ctrl stocks",d.eligible.columns[v[ok]].nunique(),
              "median delta",np.median((x-y)[ok]),"pos",((x-y)[ok]>0).mean())
        paired(t,stocks,x,y,key,scale=1)


def run(d):
    panel(d)
    a,b,fs = inputs(d)
    ix,u,v = choose(a,b,fs)
    for f,width in fs:
        x,y = f[ix,u],f[ix,v]
        print(width,x.mean(),y.mean(),np.mean(abs(x-y)))
    observe(d,ix,u,v)


if __name__=="__main__":
    run(load())
