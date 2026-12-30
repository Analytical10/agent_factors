"""E008. 自然月最后工作日的末三分钟成交份额。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def dates(days):
    for month in days.to_period("M").unique():
        t = month.end_time.normalize()
        while t.weekday()>4:
            t -= pd.Timedelta(days=1)
        if t not in days:
            print("not trading",t.date())
            continue
        c = next((t-pd.Timedelta(weeks=n) for n in (1,2) if t-pd.Timedelta(weeks=n) in days),None)
        if c is None:
            print("no control",t.date())
            continue
        yield t,c


def detail(d,t):
    data = d.minutes(t)
    y,v,a = [data[k] for k in ("close","volume","amount")]
    grid = a.index
    assert len(grid)==241 and (grid[-6:].strftime("%H%M").tolist()==
                               ["1454","1455","1456","1457","1458","1459"])
    total = a.sum(min_count=241)
    shares = v.sum(min_count=241)
    x = pd.DataFrame({"end":a.iloc[-3:].sum(min_count=3)/total,
                      "prior":a.iloc[-6:-3].sum(min_count=3)/total,
                      "volume":v.iloc[-3:].sum(min_count=3)/shares})
    return x.where((total>0)&(shares>0)&(y.iloc[-1]>0))


def run(d):
    panel(d)
    rows = []
    missing = []
    for n,(t,c) in enumerate(dates(d.eligible.index)):
        try:
            event,base = detail(d,t),detail(d,c)
        except FileNotFoundError as err:
            missing.append((str(t.date()),str(c.date()),str(err.filename).split(chr(92))[-1]))
            continue
        f = event.join(base,how="outer",lsuffix="T",rsuffix="C")
        f["t"],f["c"],f["s"] = t,c,f.index
        f["e"] = f.index.isin(event.index)
        f["b"] = f.index.isin(base.index)
        f["quarter"] = t.month%3==0
        rows.append(f)
        if (n+1)%12==0:
            print("read",n+1,t.date(),flush=True)
    print("missing",missing)
    full = pd.concat(rows,ignore_index=True)
    for col,days,k in (("e","t","endT"),("b","c","endC")):
        print(col,int(full[col].sum()),full[full[col]].s.nunique(),full[days].nunique(),
              full[k].notna().sum(),100*full[k].mean())
    q = full.dropna()
    for key in ("end","prior","volume"):
        u,v = q[key+"T"],q[key+"C"]
        paired(q.t,q.s,u,v,key)
        diff = (100*(u-v)).groupby(q.t).mean()
        print("daily mean,median,pos,n, min max and dates",diff.mean(),diff.median(),
              (diff>0).sum(),len(diff),diff.min(),diff.idxmin().date(),diff.max(),diff.idxmax().date(),
              "pair median",100*(u-v).median())
        if key=="end":
            print("top absolute",diff.loc[diff.abs().nlargest(6).index].to_string())
    for tag,f in q.groupby("quarter"):
        print("quarter",tag)
        paired(f.t,f.s,f.endT,f.endC,"end",annual=False)
        diff = (100*(f.endT-f.endC)).groupby(f.t).mean()
        print("by day",diff.mean(),diff.median(),(diff>0).sum(),len(diff))


if __name__=="__main__":
    run(load())
