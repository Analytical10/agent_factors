"""E011 深入 1. 在普通整点中匹配成交笔数，观察剩余幅度差。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired
from .e011_01 import windows


def run(d):
    panel(d)
    rows,missing = [],[]
    for no,t in enumerate(d.eligible.index[3::5]):
        try:
            codes,ok,z = windows(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        j = np.flatnonzero(ok.all(axis=0))
        x = z["count"][:,j]
        cost = np.abs(np.log(x[1:]/x[0]))
        k = 1+np.argmin(cost,axis=0)
        q = pd.DataFrame({"t":t,"s":codes[j],"k":k,"keep":cost.min(axis=0)<=.10})
        for key,y in z.items():
            q[key+"0"] = y[0,j]
            q[key+"1"] = y[k,j]
            q[key+"avg"] = y[1:,j].mean(axis=0)
        rows.append(q)
        if no==0 or (no+1)%100==0:
            print(no+1,t.date(),flush=True)
    f = pd.concat(rows,ignore_index=True)
    print("missing",missing,"grid",len(f),f.s.nunique(),f.t.nunique())
    print("raw new sample",f[["range0","rangeavg","share0","shareavg"]].mean().to_dict())
    q = f[f.keep]
    print("matched",len(q),q.s.nunique(),q.t.nunique(),q[["count0","count1","rangeavg"]].mean().to_dict())
    for key in ("range","share","jump"):
        paired(q.t,q.s,q[key+"0"],q[key+"1"],key,scale=1)
    for k,p in q.groupby("k"):
        print("ctrl",k,"n/stocks/days",len(p),p.s.nunique(),p.t.nunique())
        paired(p.t,p.s,p.range0,p.range1,"range",scale=1,annual=False)


if __name__=="__main__":
    run(load())
