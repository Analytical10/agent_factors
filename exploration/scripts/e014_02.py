"""E014 深入 1. 在两只参照股中段价格变动接近时重查成交同步。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e014_01 import triples


def sample(d,t):
    bars = d.minutes(t)
    time = bars["close"].index
    minute = time.hour*60+time.minute
    assert (len(time)==241 and (minute[1:121]==np.arange(570,690)).all()
            and (minute[121:]==np.arange(780,900)).all())
    keep = np.r_[16:106,136:226]
    y,v,a = (bars[key].reindex(columns=d.eligible.columns).to_numpy(float)[keep].reshape(12,15,-1)
             for key in ("close","volume","amount"))
    five = a.reshape(12,3,5,-1).sum(axis=2)
    total = five.sum(axis=1)
    valid = np.isfinite(five).all(axis=1)&(five>0).all(axis=1)
    frac = five[:,1,:]/np.where(valid,total,np.nan)
    trade = np.isfinite(y)&(y>0)&(a>0)&(v>0)
    price = np.where(trade,y,np.nan)
    change = np.log(price[:,9]/price[:,4])
    return frac,change


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    rows,missing = [],[]
    candidate = 0
    for i in range(4,len(days),5):
        try:
            p,r = sample(d,days[i])
        except FileNotFoundError:
            missing.append(str(days[i].date()))
            continue
        candidate += int((p>=.55).sum())
        a,b,c = triples(d,i)
        k,j = np.where(p[:,a]>=.55)
        u,v,w = a[j],b[j],c[j]
        rows.append(pd.DataFrame({"t":days[i],"s":codes[u],"p":codes[v],"o":codes[w],
                                  "x":p[k,v],"y":p[k,w],"rx":r[k,v],"ry":r[k,w]}))
        if i==4 or (i-4)%400==0:
            print(i,days[i].date(),candidate,flush=True)
    f = pd.concat(rows,ignore_index=True)
    g = f.dropna(subset=["x","y"])
    h = g.dropna()
    print("files",missing,"events",candidate,"matched",len(f),"both P",len(g),"both prices",len(h))
    for label,q in [("all",g),("close",h[abs(h.rx-h.ry)<=.001])]:
        print(label,len(q),q.s.nunique(),q.p.nunique(),q.o.nunique(),q.t.nunique())
        print("mean abs change,abs difference bp",1e4*q.rx.abs().mean(),1e4*q.ry.abs().mean(),
              1e4*(q.rx-q.ry).abs().mean())
        paired(q.t,q.s,q.x,q.y,label+" share",annual=label=="close")
        paired(q.t,q.s,q.x>=.55,q.y>=.55,label+" peak",annual=label=="close")


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
