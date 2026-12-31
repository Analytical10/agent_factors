"""E051 深入 2。两组各六只同行，使用同一票数门槛，固定随机种子。"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import logbp
from .e051_01 import describe,pair,observe


def balanced(d):
    t,s = d.eligible.axes
    h = d.daily
    r = logbp(h["close"],h["preclose"]).where(d.eligible.shift(fill_value=False)).to_numpy()
    ind = h["industry"].to_numpy()
    labels = pd.Index(np.unique(ind[pd.notna(ind)]))
    rng = np.random.default_rng(5103)
    rows,work = [],{}
    tally = np.zeros(4,np.int64)
    for k,x in enumerate(r):
        j = labels.get_indexer(ind[k])
        ok = (j>=0)&np.isfinite(x)
        if not ok.any():
            continue
        split = np.zeros(len(j),bool)
        parts = []
        for code in np.unique(j[ok]):
            ids = rng.permutation(np.flatnonzero(ok&(j==code)))
            a,b = ids[::2],ids[1::2]
            split[a] = True
            parts.append((code,a,b))
        for code,a,b in parts:
            tally[0] += 1
            if len(a)<6 or len(b)<6:
                continue
            tally[1] += 1
            ext = ok&(j!=code)
            y1,y2 = x[ext&split],x[ext&~split]
            if min(len(y1),len(y2))<150:
                continue
            tally[2] += 1
            u,v = a[:6],b[:6]
            assert len(set(np.r_[u,v]))==12
            ma,mb = y1.mean(),y2.mean()
            shock = x[u].mean()-ma
            side = np.sign(shock)
            size = abs(shock)
            if size<60:
                continue
            tally[3] += 1
            y = side*(x[u]-ma)
            z = side*(x[v]-mb)
            gain,frac = z.mean(),(z>0).mean()
            work[k,code] = (u,v)
            rows.append((k,t[k].year,code,side,size,ma,6,6,100*(y>0).mean(),
                         np.std(y),max(abs(y)),np.median(y),True,mb,gain,frac*100,
                         100.*(gain>0),100.*(gain>=60),100.*((gain>=60)&(frac>=2/3)),
                         (y>0).sum()>=4))
    cols = "date year sector sign scale outside nA nB breadth spread maxabs median valid control observed fraction agree strong confirm broad"
    f = pd.DataFrame(rows,columns=cols.split())
    print("all sectors,12,external,move",tally.tolist())
    assert f[["date","sector"]].duplicated().sum()==0 and len(f)==tally[-1]
    axes = SimpleNamespace(eligible=pd.DataFrame(index=t,columns=labels))
    return f,work,axes


def run(d):
    panel(d)
    f,w,axes = balanced(d)
    for label,z in f.groupby("broad"):
        describe(z,w,"broad" if label else "narrow")
    base = {"scale":15,"outside":75}
    for label,limits in (("six",base),("shape",dict(base,spread=50,maxabs=100))):
        a,b = pair(f,limits)
        observe(f,w,axes,a,b,tag=label)


if __name__=="__main__":
    run(load(industry=True))
