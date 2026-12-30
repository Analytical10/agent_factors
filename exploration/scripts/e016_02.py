"""E016 深入 1. 旧基准与触发前活动的对照。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired
from .e016_01 import pairs


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    i,u,v,B = pairs(d)
    a = d.daily["amount"].astype(float)
    old = a.shift(21).rolling(20).median().to_numpy()
    pre = a.shift().rolling(5).median().to_numpy()
    complete = np.isfinite(old[i,u])&np.isfinite(old[i,v])
    print("old baseline",np.isfinite(old[i,u]).sum(),np.isfinite(old[i,v]).sum(),complete.sum())
    series = {}
    for n in ("B","pre",1,5,10):
        vals = B if n=="B" else pre if n=="pre" else d.after("amount",n).to_numpy(float)
        x,y = (100*np.log(vals[i,j]/old[i,j]) for j in (u,v))
        complete &= np.isfinite(x)&np.isfinite(y)
        series[n] = (x,y)
        ok = np.isfinite(x)&np.isfinite(y)
        print("independent",n,np.isfinite(x).sum(),np.isfinite(y).sum(),np.nanmean(x),np.nanmean(y),
              "paired",ok.sum(),x[ok].mean(),y[ok].mean())
    t,s = days[i[complete]],codes[u[complete]]
    print("complete",len(t),s.nunique(),codes[v[complete]].nunique(),t.nunique())
    for z,(x,y) in series.items():
        print("old",z,x[complete].mean(),y[complete].mean(),(x-y)[complete].mean())
    for n in (1,5,10):
        x,y = ((after-before)[complete] for after,before in zip(series[n],series["pre"]))
        paired(t,s,x,y,"vs five "+str(n),scale=1,annual=n==10)
        stock = pd.Series(x-y,index=s).groupby(level=0).mean()
        print("stock mean,positive/n",stock.mean(),(stock>0).sum(),len(stock))


if __name__=="__main__":
    run(load())
