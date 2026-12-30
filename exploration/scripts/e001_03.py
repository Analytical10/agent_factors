"""E001 深入 2. 各自开盘宽度及同日反向缺口配对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e001_02 import ticks
from .paired import panel, paired


def run(d):
    panel(d)
    _, _, inner, gap, (op, hi, lo, cl, pc, k) = ticks(d)
    h = d.daily
    A = np.log(h["high"].astype(float)/h["low"]).shift().rolling(20).mean()
    i,j = np.where(inner)
    o,u,v,c,p,w,g,a = [r.to_numpy()[i,j] for r in (op,hi,lo,cl,pc,k,gap,A)]
    f = pd.DataFrame({"t":inner.index[i],"s":inner.columns[j],"up":g>0,
                      "g":abs(g),"r":abs(g)/a,
                      "T":np.where(g>0,o-v>=w+1,u-o>=w+1),
                      "B":np.where(g>0,u-o>=w+1,o-v>=w+1)})
    prev = d.eligible.shift(fill_value=False)
    denom = (gap.notna()&prev).sum(axis=1).to_numpy()[i]-1
    assert (denom>0).all()
    ndown = ((gap<0)&prev).sum(axis=1).to_numpy()[i]-(g<0)
    nup = ((gap>0)&prev).sum(axis=1).to_numpy()[i]-(g>0)
    f["broad"] = np.where(g>0,nup,ndown)/denom>=2/3
    for key,q in f.groupby(["up","broad"]):
        print("up,broad",*key)
        paired(q.t,q.s,q["T"],q.B,"all",annual=True)
    matches = []
    for t,day in f.groupby("t"):
        down = day.index[~day.up].to_numpy()
        up = day.index[day.up].to_numpy()
        dg = abs(f.g.values[down,None]-f.g.values[up])
        dr = abs(f.r.values[down,None]-f.r.values[up])
        x,y = np.where((dg<=.003)&(dr<=.10))
        cost = dg[x,y]/.003+dr[x,y]/.10
        used = set()
        for z in np.argsort(cost,kind="stable"):
            m,n = down[x[z]],up[y[z]]
            if m not in used and n not in used:
                matches.append((m,n))
                used.update((m,n))
    d0,d1 = [f.loc[list(ix)].reset_index(drop=True) for ix in zip(*matches)]
    for q in (d0,d1):
        print("up",q.up.iloc[0],"g,r",q.g.mean(),q.r.mean())
        paired(q.t,q.s,q["T"],q.B,"matched")
    paired(d0.t,d0.s,(d0["T"].astype(float)+d1["T"])/2,(d0.B.astype(float)+d1.B)/2,"joint")


if __name__=="__main__":
    run(load(raw=True))
