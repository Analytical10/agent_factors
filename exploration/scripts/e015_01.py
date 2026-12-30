"""E015. 星期五到星期一与同股普通隔夜缺口，同期截面中心和个股偏离。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def intervals(days):
    for d in days:
        if d.weekday()!=0 or d-pd.Timedelta(days=3) not in days:
            continue
        baseline = d-pd.Timedelta(days=4)
        if baseline in days and d-pd.Timedelta(days=5) in days:
            yield d,baseline


def gaps(d):
    h = d.daily
    g = np.log(h["open"].astype(float)/h["preclose"]).where(d.eligible.shift(fill_value=False))
    n = g.notna().sum(axis=1)-1
    rest = g.rsub(g.sum(axis=1),axis=0).div(n.where(n>0),axis=0)
    return g*10000,rest*10000


def collect(d, schedule):
    g,peer = gaps(d)
    rows = []
    for t,b in schedule:
        f = pd.DataFrame({"t":t,"c":b,"s":g.columns,"x":g.loc[t].values,"y":g.loc[b].values,
                          "mx":peer.loc[t].values,"my":peer.loc[b].values})
        rows.append(f)
    return pd.concat(rows,ignore_index=True)


def report(f):
    for col,key in [("x","t"),("y","c")]:
        h = f[f[col].notna()]
        print("own",col,len(h),h.s.nunique(),h[key].nunique(),h[col].abs().mean())
    q = f.dropna()
    print("matched",len(q),q.t.nunique(),q.s.nunique(),"ctrl dates",q.c.nunique())
    for key,x,y in [("abs",q.x.abs(),q.y.abs()),("net",(q.x-q.mx).abs(),(q.y-q.my).abs()),
                    ("market",q.mx.abs(),q.my.abs()),("tail",(q.x.abs()>=100)*100.,(q.y.abs()>=100)*100.)]:
        paired(q.t,q.s,x,y,key,scale=1,annual=key in ("abs","net"))
        z = (x-y).groupby(q.t).mean()
        print("day equal median pos n",z.mean(),z.median(),(z>0).sum(),len(z),
              "raw medians",x.median(),y.median())


def run(d):
    panel(d)
    report(collect(d,intervals(d.eligible.index)))


if __name__=="__main__":
    run(load())
