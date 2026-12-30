"""E022 深入 2. 末段成交额占比匹配，排除月末工作日。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e022_01 import collect,candidates,describe
from .e022_02 import prematch,compare
from .daily_pairs import match,balance
from .event_paths import report,segments,fmt,delete


def full(d,z,fs):
    alt = prematch(z,fs)
    return alt+[(np.log(z[-1]),.50)]


def run(d):
    panel(d)
    t,s = d.eligible.axes
    z = collect(d,np.arange(21,len(t),2))
    a,b,fs = candidates(d,z)
    alt = full(d,z,fs)
    compare(d,z,fs,match(a,b,alt[:-1],1))
    i,u,v = match(a,b,alt,1)
    if not len(i):
        return
    balance(i,u,v,[("log share",alt[-1][0]),("pre amount",alt[3][0])])
    describe(d,(i,u,v),z,fs)
    q = np.sign(z[0][i,u])
    far = (t[i]+pd.offsets.BMonthEnd(0))!=t[i]
    g,p = segments(d)
    for name,f in [("gap",g),("post",p)]:
        x,y = q*f[i,u],q*f[i,v]
        report(d,i[far],u[far],v[far],x[far],y[far],"no month end "+name,
               annual=name=="post",detail=name=="post")
        ok = np.isfinite(x+y)
        d1 = pd.Series((x-y)[ok],index=t[i[ok]])
        d2 = d1.groupby(level=0).agg(["size","mean"])
        print("largest date",d2["size"].max(),"max share",d2["size"].max()/len(d1),
              "median day",d2["mean"].median(),"no month end",far.sum())
        ids = pd.factorize(d.daily["industry"].to_numpy()[i[ok],u[ok]])[0]+1
        print("leave event sector",len(np.unique(ids)),fmt(*delete(d1.to_numpy(),ids)))


if __name__=="__main__":
    run(load(raw=True,industry=True))
