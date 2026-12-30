"""E018 深入 5. 固定上移两个对数百分点的负对照，比较同日跨线差。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e018_05 import data,candidates
from .daily_pairs import match,balance
from .event_paths import paths,segments,delete,fmt,logbp


def side(d,idx,g,p,days):
    i,u,v = idx
    mask = np.isin(i,days)
    i,u,v = i[mask],u[mask],v[mask]
    t,s = d.eligible.axes
    print("same day input",len(i),s[u].nunique(),s[v].nunique(),t[i].nunique())
    out = []
    for z in [g,p]:
        x,y = -z[i,u],-z[i,v]
        keep = np.isfinite(x+y)
        print("visible",np.isfinite(x).sum(),np.isfinite(y).sum(),keep.sum(),
              s[u[keep]].nunique(),s[v[keep]].nunique(),t[i[keep]].nunique(),
              fmt(x[keep].mean(),y[keep].mean(),(x-y)[keep].mean()))
        out.append(pd.Series((x-y)[keep],index=t[i[keep]]).groupby(level=0).mean())
    return out


def run(d):
    panel(d)
    c,y,R,A,L,prior,loc,floor,base,fs = data(d)
    actual = match(*candidates(c,floor,base),fs,5)
    assert len(actual[0])==1670
    high = floor*np.exp(.02)
    fake = match(*candidates(c,high,base),fs,5)
    i,u,v = fake
    never = (d.daily["low"]>floor).to_numpy()
    print("no intraday old low",never[i,u].sum(),never[i,v].sum())
    balance(i,u,v,[("prior",prior),("location",loc),("Tdrop",-1e4*y),
                   ("pre-distance",logbp(c.shift(),high))])
    g,p = segments(d)
    paths(d,i,u,v,-1,parts=(g,p))
    days = np.intersect1d(actual[0],i)
    print("overlap scheduled",len(days))
    left = side(d,actual,g,p,days)
    right = side(d,fake,g,p,days)
    for label,x,y0 in zip(["gap","post"],left,right):
        frame = pd.concat([x,y0],axis=1).dropna()
        diff = frame.iloc[:,0]-frame.iloc[:,1]
        print(label,"n",len(diff),"real/ref/delta/med,pos",fmt(*frame.mean(),diff.mean(),diff.median()),(diff>0).sum())
        for year,a in frame.groupby(frame.index.year):
            z = a.iloc[:,0]-a.iloc[:,1]
            print(year,len(a),fmt(*a.mean(),z.mean(),z.median()),(z>0).sum())
        print("delete day,month",fmt(*delete(diff.to_numpy(),frame.index.values),
                                      *delete(diff.to_numpy(),frame.index.to_period("M").asi8)))


if __name__=="__main__":
    run(load())
