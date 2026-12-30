"""E007 深入 1. 连跌与次日低开，区分平开并加入原价档位控制。"""
import numpy as np
from exploration.data import load
from .e007_01 import compute,future
from .paired import paired,panel
from .e004_01 import choose


def rolling(a,b,fs):
    until = np.zeros(a.shape[1],int)
    pairs = []
    for i in range(len(a)):
        free = until<=i
        u,v = np.flatnonzero(free&a[i]),np.flatnonzero(free&b[i])
        if not len(u) or not len(v):
            continue
        loss = np.zeros((len(u),len(v)))
        for f,w in fs:
            z = abs(f[i,u,None]-f[i,v])/w
            loss += np.where(z<=1,z,np.inf)
        m,n = np.where(np.isfinite(loss))
        for k in np.argsort(loss[m,n],kind="stable"):
            p,q = u[m[k]],v[n[k]]
            if until[p]<=i and until[q]<=i:
                until[p]=until[q]=i+4
                pairs.append((i,p,q))
    return np.asarray(pairs,dtype=int).T


def run(d):
    panel(d)
    r,path,normal = compute(d)
    x,y,z = -r,-r.shift(),-r.shift(2)
    ready = (normal>0)&(x>0)&(y+z>0)
    a,b = (ready&(y>0)&(z>0)).to_numpy(),(ready&(y*z<0)).to_numpy()
    fs = [(path.to_numpy(),.006),(r.to_numpy(),.004),(np.log(normal.to_numpy()),.2)]
    price = np.log(d.daily["raw_close"].to_numpy(float))
    grid = ((np.arange(len(r))-22)%4==0)[:,None]
    dates,codes = d.eligible.axes
    obs = future(d)
    for label,(i,u,v) in [("original",choose(a&grid,b&grid,fs)),
                          ("price",rolling(a,b,fs+[(price,.25)]))]:
        print(label,"pairs",len(i),codes[u].nunique(),codes[v].nunique(),dates[i].nunique(),
              "last",sum(i==len(r)-1),"price abs diff",np.mean(abs(price[i,u]-price[i,v])))
        for j,key in enumerate(("low","flat","high","full-down")):
            h = obs["full" if j==3 else "gap"]
            sign = np.sign(np.where(abs(h)<1e-7,0,h))
            same = np.where(np.isfinite(h),(sign==(-1,0,1,-1)[j]).astype(float),np.nan)
            p,q = same[i,u],same[i,v]
            ok = np.isfinite(p)&np.isfinite(q)
            print(key,"own",np.isfinite(p).sum(),np.isfinite(q).sum(),100*np.nanmean(p),100*np.nanmean(q),
                  "ctrl stocks",codes[v[ok]].nunique())
            paired(dates[i],codes[u],p,q,key,annual=label=="price" or key=="flat")
        h = obs["gap"]
        p,q = h[i,u],h[i,v]
        nonflat = np.isfinite(p)&np.isfinite(q)&(abs(p)>=1e-7)&(abs(q)>=1e-7)
        paired(dates[i[nonflat]],codes[u[nonflat]],p[nonflat]<0,q[nonflat]<0,"both changed")


if __name__=="__main__":
    run(load(raw=True))
