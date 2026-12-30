"""E030 深入 1. 前期和 T 成交接近时比较原假说及行业成分。"""
import numpy as np
from exploration.data import load
from .e030_01 import inputs,check
from .event_paths import segments,report
from .daily_pairs import match
from .e020_02 import residual
from .paired import panel


def run(d):
    panel(d)
    a,b,fs,extra = inputs(d)
    alt = fs+[(extra["pre amount"],.3),(extra["T amount"],.35)]
    i,u,v = match(a,b,alt,1)
    check(d,(i,u,v),alt,extra)
    sec = d.daily["industry"].to_numpy()
    for nm,f in zip(["gap","post","amount"],[*segments(d),extra["T+1 amount"].to_numpy()]):
        r = residual(f,sec)
        x,y = [f[i,j] for j in (u,v)]
        rx,ry = [r[i,j] for j in (u,v)]
        ok = np.isfinite(rx+ry)
        report(d,i[ok],u[ok],v[ok],x[ok],y[ok],"fixed "+nm,
               own=False,detail=False,annual=nm!="gap")
        report(d,i[ok],u[ok],v[ok],(x-rx)[ok],(y-ry)[ok],"peers "+nm,
               own=False,detail=False,annual=False)
        if nm=="amount":
            report(d,i,u,v,rx,ry,"sector amount")
    diff = (extra["T+1 amount"]-extra["T amount"]).to_numpy()
    report(d,i,u,v,diff[i,u],diff[i,v],"amount change")


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv","total_mv"),industry=True))
