"""E002 深入 1. 事后加入等周距后侧观察，不改事件识别。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired, panel
from .e002_01 import relative, calendar


def run(d):
    panel(d)
    days = d.eligible.index
    delta = days.to_series().diff().dt.days
    data = {k:relative(d.daily[k]) for k in ("amount","volume")}
    data["raw"] = np.log(d.daily["amount"].astype(float).where(d.daily["amount"]>0))
    samples = []
    for t,b in calendar(days):
        if b is None:
            continue
        c = t + (t-b)
        if c not in days or not 1<=delta.loc[c]<=3:
            print("invalid after", t.date(), c.date())
            c = None
        r = pd.DataFrame({"s":d.eligible.columns,"t":t,"b":b,"c":c})
        for key,x in data.items():
            for side,date in (("t",t),("b",b),("c",c)):
                r[key+side] = x.loc[date].values if date is not None else np.nan
        samples.append(r)
    f = pd.concat(samples,ignore_index=True)
    base = f.dropna(subset=["amountt","volumet","amountb","volumeb"])
    q = base.dropna()
    print("initial pairs, after ok, common",len(base),f.amountc.notna().sum(),len(q),q.c.nunique())
    for name,u in [("after", f.dropna(subset=["amountt","volumet","amountc","volumec"])),("joint",q)]:
        print(name,len(u),u.s.nunique(),u.t.nunique())
        paired(u.t,u.s,u.amountt,u.amountc,"event v after",annual=name=="joint")
    for key in data:
        x,y,z = (q[key+j] for j in "tbc")
        paired(q.t,q.s,x,(y+z)/2,key+" symmetric",annual=key!="raw")
        diff = (100*(x-(y+z)/2)).groupby(q.t).mean()
        print(key,"positive/total",int((diff>0).sum()),len(diff),
              "day mean/median",diff.mean(),diff.median(),"vs before",100*(x-y).mean(),"vs after",100*(x-z).mean())
        if key=="amount":
            rising = (x-y).groupby(q.t).mean()>0
            above = (x-z).groupby(q.t).mean()>0
            print("higher than before/after/both",rising.sum(),above.sum(),(rising&above).sum())
            print(diff.round(2).to_string())


if __name__=="__main__":
    run(load())
