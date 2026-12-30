"""E016. 首次放量日与普通日配对，观察冻结基准下的后续成交。"""
import numpy as np
from exploration.data import load
from .paired import paired,panel,shape


def pairs(d):
    h = d.daily
    a = h["amount"].astype(float)
    level = a.shift().rolling(20).median()
    jump = np.log(a/level)
    r = np.log(h["close"].astype(float)/h["preclose"])
    rng = np.log(h["high"].astype(float)/h["low"])
    normal = rng.shift().rolling(20).mean()
    valid = ((normal>0)&(rng>0)&(a>0)&(level>0)
             &(a.shift().rolling(5).max()<2*level)&(r.abs()>=1e-7))
    active = valid & (a>=2.5*level)
    base = valid & (a>=.8*level)&(a<=1.25*level)
    fs = [(np.log(level.to_numpy()),.5),(np.log(normal.to_numpy()),.2),
          (np.log(rng.where(rng>0).to_numpy()),.2),(r.to_numpy(),.008)]
    print("active/base",shape(active),shape(base))
    rows = []
    until = np.zeros(len(a.columns),int)
    for i in range(len(a)):
        for sign in (1,-1):
            free = (until<=i)&(sign*r.iloc[i].values>0)
            u,v = [np.flatnonzero(x.iloc[i].values&free) for x in (active,base)]
            if not len(u) or not len(v):
                continue
            cost = np.zeros((len(u),len(v)))
            for f,w in fs:
                m = abs(f[i,u,None]-f[i,v])/w
                cost += np.where(m<=1,m,np.inf)
            x,y = np.where(np.isfinite(cost))
            for k in np.argsort(cost[x,y],kind="stable"):
                z,q = u[x[k]],v[y[k]]
                if until[z]<=i and until[q]<=i:
                    rows.append((i,z,q))
                    until[z]=until[q]=i+11
    i,u,v = np.asarray(rows,dtype=int).T
    print("match differences",[(float(np.mean(f[i,u]-f[i,v])),
          float(np.mean(abs(f[i,u]-f[i,v])))) for f,w in fs])
    print("t log ratios",100*jump.to_numpy()[i,u].mean(),100*jump.to_numpy()[i,v].mean())
    return i,u,v,level.to_numpy()


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    i,u,v,level = pairs(d)
    print("selected",len(i),codes[u].nunique(),codes[v].nunique(),days[i].nunique())
    complete = np.ones(len(i),bool)
    stats = []
    for n in (1,5,10):
        f = d.after("amount",n).to_numpy(float)
        a,b = (100*np.log(f[i,j]/level[i,j]) for j in (u,v))
        ok = np.isfinite(a)&np.isfinite(b)
        complete &= ok
        stats.append((a,b))
        print(n,"censored",int((i+n>=len(days)).sum()),"own",np.isfinite(a).sum(),np.isfinite(b).sum(),
              np.nanmean(a),np.nanmean(b),"paired ctrl stocks",codes[v[ok]].nunique())
        paired(days[i],codes[u],a,b,"log",scale=1)
        print("paired medians",np.median(a[ok]),np.median(b[ok]),
              "above normal",np.mean(a[ok]>0),np.mean(b[ok]>0))
    print("complete",complete.sum(),codes[u[complete]].nunique(),codes[v[complete]].nunique(),days[i[complete]].nunique())
    for x,y in stats:
        print("both valid",x[complete].mean(),y[complete].mean(),(x-y)[complete].mean())


if __name__=="__main__":
    run(load())
