"""E026 深入 1. 加入股价控制，保持同一配对检验行业变化的影响。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .e026_02 import inputs,check
from .event_paths import segments,report
from .e020_02 import residual


def compare(d,idx,q):
    i,u,v = idx
    sector = d.daily["industry"].to_numpy()
    for name,z in zip(["gap","post"],segments(d)):
        r = residual(z,sector)
        a,b = (q*z[i,j] for j in (u,v))
        x,y = (q*r[i,j] for j in (u,v))
        valid = np.isfinite(x+y)
        for lab,w,l in [("fixed",a,b),("peers",a-x,b-y)]:
            report(d,i[valid],u[valid],v[valid],w[valid],l[valid],lab+" "+name,
                   annual=name=="post",detail=False,own=False)
        for lab,k in [("up",q>0),("down",q<0)]:
            report(d,i[k],u[k],v[k],x[k],y[k],"adjusted "+lab+" "+name,
                   annual=name=="post",detail=name=="post")


def run(d):
    panel(d)
    a,b,fs,ratio = inputs(d)
    raw = d.daily["raw_close"].astype(float)
    price = np.log(raw.where(raw>0))
    alt = fs+[(price,.5)]
    i,u,v = match(a,b,alt,1)
    balance(i,u,v,[("log price",price)])
    check(d,(i,u,v),alt,ratio)
    compare(d,(i,u,v),np.sign(fs[0][0].to_numpy()[i,u]))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
