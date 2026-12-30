"""E012 深入 1. 用相邻窗口和低尾事件区分时刻锁定与一般离散。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e012_01 import slices,pair_at_time


def run(d):
    panel(d)
    days,stocks = d.eligible.axes
    lag = np.log(d.daily["amount"].astype(float).shift().rolling(20).median().to_numpy())
    rows,missing = [],[]
    n0 = n1 = 0
    for i in range(20,len(days),2):
        t = days[i]
        try:
            frac,vol = slices(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        pairs = []
        for k in range(12):
            a,b,ps = pair_at_time(frac[k],vol[k],lag[i])
            n0 += a
            n1 += b
            pairs.extend((k,u,v) for u,v in ps)
        if not pairs:
            continue
        future = np.full_like(frac,np.nan)
        if i+1<len(days):
            try:
                future,_ = slices(d,days[i+1])
            except FileNotFoundError:
                missing.append(str(days[i+1].date()))
        k,u,v = np.asarray(pairs,dtype=int).T
        sel = (k%6>=1)&(k%6<=4)
        k,u,v = k[sel],u[sel],v[sel]
        if not len(k):
            continue
        row = {"t":t,"s":stocks[u],"b":stocks[v]}
        for l,offset in enumerate((-1,0,1)):
            row["x"+str(l)] = future[k+offset,u]
            row["y"+str(l)] = future[k+offset,v]
        rows.append(pd.DataFrame(row))
        if i==20 or i%300==0:
            print(i,t.date(),sum(map(len,rows)),flush=True)
    print("missing",missing)
    f = pd.concat(rows,ignore_index=True)
    print("before",len(f),f.t.nunique(),f.s.nunique(),f.b.nunique())
    for k in range(3):
        x,y = f["x"+str(k)],f["y"+str(k)]
        print(k,x.count(),y.count(),(x.notna()&y.notna()).sum(),
              100*(x.dropna()>=.55).mean(),100*(y.dropna()>=.55).mean())
    q = f.dropna()
    print("joint",len(q),q.t.nunique(),q.s.nunique(),q.b.nunique())
    for label,func in [("peak",lambda x:x>=.55),("low",lambda x:x<=2/3-.55),("level",lambda x:x)]:
        m = []
        for k in range(3):
            x,y = func(q["x"+str(k)]).astype(float),func(q["y"+str(k)]).astype(float)
            print(label,k,100*x.mean(),100*y.mean(),100*(x-y).mean())
            m.append(x-y)
        paired(q.t,q.s,m[1],(m[0]+m[2])/2,label+" diff versus adjacent")
        print("per year central", (100*m[1].groupby(q.t.dt.year).mean()).round(4).tolist())


if __name__=="__main__":
    run(load())
