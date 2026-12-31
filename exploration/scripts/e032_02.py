"""E032 深入 1. 控制价位与流通市值，用事件前一日核对次日成交份额来源。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .event_paths import report
from .e032_01 import opening,inputs,check


def decompose(d,i,u,v,share,cash):
    a,b = share.shift(),share.shift(-1)
    prior,later = cash.shift(),cash.shift(-1)
    pos = (a>0)&(b>0)&(prior>0)&(later>0)
    for name,x in [("previous pct",100*a),("change pct",100*(b-a)),
                   ("next zero pct",100*(b==0).where(b.notna()).astype(float))]:
        z = x.to_numpy()
        report(d,i,u,v,z[i,u],z[i,v],name,annual=True,detail=name=="change pct")
    # 只在两个时点均有正成交时可由开盘额和占比还原分钟总额。
    na,nb = prior.where(pos),later.where(pos)
    da,db = na/a.where(pos),nb/b.where(pos)
    x = np.log(nb/na)
    y = np.log(db/da)
    z = np.log(b.where(pos)/a.where(pos))
    assert np.nanmax(abs(x-y-z).to_numpy())<1e-7
    print("identity checked")
    for label,f in [("log cash change",x),("log total change",y),("log share change",z)]:
        val = f.to_numpy()
        report(d,i,u,v,val[i,u],val[i,v],label)


def run(d):
    panel(d)
    share,cash = opening(d)
    a,b,fs,extra = inputs(d,share,cash)
    P = extra["T price"].astype(float)
    alt = fs+[(np.log(P.where(P>0)),.45),(extra["ln mv"],.75)]
    i,u,v = match(a,b,alt,1)
    check(d,(i,u,v),alt,extra,share)
    if len(i):
        decompose(d,i,u,v,share,cash)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
