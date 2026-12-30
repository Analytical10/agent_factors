"""E010. 一半代码确定上涨/下跌日，另一半观察方向一致性与横截面离散。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired


def contrast(d, reverse=False, anchor="median"):
    h = d.daily
    r = np.log(h["close"].astype(float)/h["preclose"]).where(d.eligible.shift(fill_value=False))
    days,codes = r.axes
    last = codes.str.extract(r"(\d{6})",expand=False).str[-1].astype(int).to_numpy()
    selected = last%2==int(reverse)
    x,y = r.loc[:,selected],r.loc[:,~selected]
    center = x.median(axis=1) if anchor=="median" else x.mean(axis=1)
    hist = center.abs().shift().rolling(20).mean()
    ready = (hist>0)&(x.count(axis=1)>=250)&(abs(center)>=.01)
    print("candidate",anchor,reverse,x.shape[1],y.shape[1],
          (ready&(center<0)).sum(),(ready&(center>0)).sum(),flush=True)
    used = set()
    dates = []
    for i in np.flatnonzero(ready):
        choices = []
        for k in range(i-1,max(-1,i-81),-1):
            if k in used or days[i].year!=days[k].year or not ready.iloc[k] or center.iloc[k]*center.iloc[i]>=0:
                continue
            a = abs(abs(center.iloc[k])-abs(center.iloc[i]))/.0025
            b = abs(np.log(hist.iloc[k]/hist.iloc[i]))/.40
            if a<=1 and b<=1:
                choices.append((a+b,k))
        if not choices:
            continue
        _,k = min(choices,key=lambda pair:pair[0])
        used.update([i,k])
        dates.append((i,k) if center.iloc[i]<0 else (k,i))
    dn,up = np.array(dates,dtype=int).T
    print("dates",len(dates),"later down",int((dn>up).sum()),"gap",np.median(abs(dn-up)))
    for z in (dn,up):
        print("abs median/mean, lag, N observations/stocks",
              1e4*center.iloc[z].abs().mean(),1e4*hist.iloc[z].mean(),
              int(y.iloc[z].count().sum()),y.iloc[z].notna().any().sum())
    down,rise = y.iloc[dn].to_numpy(),y.iloc[up].to_numpy()
    same = np.isfinite(down)&np.isfinite(rise)
    assert (same.sum(axis=1)>=100).all()
    print("common pairs, stocks, min/day",same.sum(),same.any(axis=0).sum(),same.sum(axis=1).min())
    t = days[np.maximum(dn,up)]
    def stats(z,sign):
        q25,q75 = np.nanpercentile(np.where(same,z,np.nan),[25,75],axis=1)
        share = ((sign*z>=1e-7)&same).sum(axis=1)/same.sum(axis=1)
        return share, (q75-q25)
    left,right = stats(down,-1),stats(rise,1)
    for label,u,v,g in zip(("breadth","iqr"),left,right,(100,10000)):
        print(label,"per year N, down, up, diff; date pairs equal")
        for yr in [None,*range(2019,2024)]:
            keep = np.ones(len(t),dtype=bool) if yr is None else t.year==yr
            if keep.any():
                print(yr,int(keep.sum()),g*u[keep].mean(),g*v[keep].mean(),g*(u[keep]-v[keep]).mean())
        diff = g*(u-v)
        loo = (diff.sum()-diff)/(len(t)-1)
        print("positive,median,loo range, se",sum(diff>0),np.median(diff),
              loo.min(),loo.max(),diff.std(ddof=1)/np.sqrt(len(diff)))
        print("down later/earlier",diff[dn>up].mean(),diff[dn<up].mean())
    mask = same.sum(axis=0)>=10
    changes = (((down<=-1e-7).astype(float)-(rise>=1e-7))*same).sum(axis=0)
    print("stocks positive/tie/n",int((changes[mask]>0).sum()),int((changes[mask]==0).sum()),sum(mask))


def run(d):
    panel(d)
    contrast(d)


if __name__=="__main__":
    run(load())
