"""E015 深入 1. 非周一延长间隔与同星期普通隔夜，互不复用两端。"""
import pandas as pd
from exploration.data import load
from .paired import panel
from .e015_01 import intervals,collect,report


def schedule(days):
    delta = days.to_series().diff().dt.days
    used = set()
    for i,t in enumerate(days):
        if not (delta[t]>=3 and t.weekday()!=0):
            continue
        choices = [t-pd.Timedelta(weeks=k) for k in range(1,5)]
        for c in choices:
            if c not in days or delta[c]!=1:
                continue
            slots = {days[i-1],t,c,c-pd.Timedelta(days=1)}
            if len(slots)<4 or used.intersection(slots):
                continue
            used.update(slots)
            yield t,c
            break
        else:
            print("no control",t.date())


def run(d):
    panel(d)
    days = d.eligible.index
    delta = days.to_series().diff().dt.days
    assert all(delta[t]==3 and delta[b]==1 for t,b in intervals(days))
    pairs = list(schedule(days))
    print("intervals",delta.loc[[t for t,_ in pairs]].value_counts().to_dict())
    f = collect(d,pairs)
    report(f)
    q = f.dropna()
    z = ((q.x-q.mx).abs()-(q.y-q.my).abs()).groupby(q.t).mean()
    print("date gaps net",z.round(2).to_string())


if __name__=="__main__":
    run(load())
