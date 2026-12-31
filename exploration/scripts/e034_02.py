"""E034 深入 1. 限制 T 开盘差，复核两种极值方向的隔夜和次日变化。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e034_01 import inputs,check
from .event_paths import logbp,segments,report


def run(d):
    panel(d)
    a,b,fs,sign,m = inputs(d)
    h = d.daily
    gap = logbp(h["open"],h["close"].shift())
    i,u,v = match(a,b,fs+[(gap,100)],1,sign)
    check(d,(i,u,v),sign,m)
    q = sign.to_numpy()[i,u]
    for label,z in zip(("gap","post"),segments(d)):
        x,y = [z[i,j] for j in (u,v)]
        report(d,i,u,v,x,y,"natural "+label)
        for suffix,k in [("upper",q>0),("lower",q<0)]:
            report(d,i[k],u[k],v[k],x[k],y[k],"natural "+label+" "+suffix,
                   annual=True,detail=False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
