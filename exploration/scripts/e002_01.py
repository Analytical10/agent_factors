"""E002. 长休市后首个交易日，对照此前同星期普通交易日。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel, paired


def calendar(days):
    delta = days.to_series().diff().dt.days
    used = set()
    for i, t in enumerate(days):
        if not (delta.iloc[i]>=5):
            continue
        controls = [t-pd.Timedelta(weeks=j) for j in (1,2,3,4)]
        choices = [c for c in controls if c in days and c not in used and 1<=delta[c]<=3 and days.get_loc(c)>=20]
        if choices:
            used.add(choices[0])
        yield t, choices[0] if choices else None


def relative(v):
    good = v.where((v>0)&np.isfinite(v)).astype(float)
    return np.log(good/good.shift().rolling(20).median())


def run(d):
    panel(d)
    days = d.eligible.index
    stats = {x:relative(d.daily[x]) for x in ("amount","volume")}
    rows = []
    for t,c in calendar(days):
        n = d.eligible.loc[t].sum()
        if c is None:
            print("no control",t.date(),n)
            continue
        p = pd.DataFrame({"t":t,"s":d.eligible.columns,"c":c,
                          "event":d.eligible.loc[t].values, "ctrl":d.eligible.loc[c].values})
        for var,x in stats.items():
            p[var+"E"] = x.loc[t].values
            p[var+"C"] = x.loc[c].values
        rows.append(p)
        q = p.dropna()
        diff = 100*(q.amountE-q.amountC)
        print(t.date(),c.date(),int(n),int(p.ctrl.sum()),len(q),round(diff.mean(),3),round(diff.median(),3))
    f = pd.concat(rows)
    for col in ("event","ctrl"):
        print(col,f[col].sum(),f.loc[f[col],"s"].nunique(),
              f.loc[f[col],"t" if col=="event" else "c"].nunique())
    q = f.dropna()
    for var in stats:
        a,b = q[var+"E"],q[var+"C"]
        paired(q.t,q.s,a,b,var)
        z = (100*(a-b)).groupby(q.t).mean()
        print("date equal",z.mean(),"pos/n", (z>0).sum(),len(z),
              "median",z.median(),"negative fraction stocks", ((a-b).groupby(q.s).mean()<0).mean())
    print("ctrl dates",q.c.nunique(), "N",len(q),"stock",q.s.nunique())


if __name__=="__main__":
    run(load())
