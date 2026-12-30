"""E008 深入 1. 排除事后发现的集中月，比较对称日期、邻段与绝对金额。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e008_01 import dates,detail
from .paired import panel,paired


def run(d):
    panel(d)
    days = d.eligible.index
    samples = []
    for no,(t,b) in enumerate(dates(days)):
        c = t+(t-b)
        fs = []
        for key,day in (("t",t),("b",b),("c",c)):
            if day not in days:
                print("no observed day",key,t.date(),day.date())
                continue
            try:
                f = detail(d,day)
            except FileNotFoundError:
                print("missing file",day.date())
                continue
            f["abs"] = f.end*d.daily["amount"].loc[day,f.index]*1000
            fs.append(f.add_suffix(key))
        q = pd.concat(fs,axis=1)
        q["t"],q["s"],q["focus"] = t,q.index,t.month in (5,11)
        samples.append(q)
        if (no+1)%15==0:
            print("read",no+1,t.date(),flush=True)
    allrows = pd.concat(samples,ignore_index=True)
    for flag,sub in allrows.groupby("focus"):
        print("5 and 11",flag)
        for other in ("b","c"):
            f = sub.dropna(subset=["endt","end"+other])
            print(other,len(f),f.s.nunique(),f.t.nunique(),100*f.endt.mean(),100*f["end"+other].mean(),
                  100*(f.endt-f["end"+other]).mean())
        f = sub.dropna()
        u,v = f.endt,(f.endb+f.endc)/2
        x,y = f.priort,(f.priorb+f.priorc)/2
        paired(f.t,f.s,u,v,"end")
        paired(f.t,f.s,u-x,v-y,"end minus prior",annual=not flag)
        z = (100*(u-v)).groupby(f.t).mean()
        print("date mean med pos/n",z.mean(),z.median(),int((z>0).sum()),len(z))
        valid = (f.abst>0)&(f.absb>0)&(f.absc>0)
        g = f[valid]
        print("nonpositive",int((~valid).sum()))
        paired(g.t,g.s,np.log(g.abst),(np.log(g.absb)+np.log(g.absc))/2,"log absolute",annual=False)


if __name__=="__main__":
    run(load())
