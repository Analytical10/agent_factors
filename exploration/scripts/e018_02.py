"""E018 深入 1. 前一日和事件日量额变化。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e018_01 import inputs,pair
from .paired import paired,panel


def run(d):
    panel(d)
    c,y,R,A,L = inputs(d)
    for sign in (1,-1):
        i,u,v = pair(d,sign,c,y,R,A,L)
        for key in ("amount","volume"):
            x = d.daily[key].astype(float)
            fixed = x.shift(2).rolling(20).median()
            prev = np.log(x.shift()/fixed).to_numpy()
            now = np.log(x/fixed).to_numpy()
            dates,codes = c.index[i],c.columns[u]
            p,q,a,b = prev[i,u],prev[i,v],now[i,u],now[i,v]
            print(key,"prev and now",*[float(100*z.mean()) for z in (p,q,a,b)])
            paired(dates,codes,a-p,b-q,key+" change",annual=key=="amount")
            s = pd.Series(100*(a-p-b+q),index=codes).groupby(level=0).mean()
            print("stock equal, pos/n",s.mean(),int((s>0).sum()),len(s))


if __name__=="__main__":
    run(load())
