"""E020. 相似幅度、相近相对成交上行和下行后的波动差异。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel,shape
from .e002_01 import relative


def make_pairs(d):
    h = d.daily
    r = np.log(h["close"].astype(float)/h["preclose"])
    R = np.log(h["high"].astype(float)/h["low"])
    A = R.shift().rolling(20).mean()
    L = relative(h["amount"])
    eligible = (A>0)&(R>0)&np.isfinite(L)&(r.abs()>=.02)&(r.abs()<.05)
    down,up = eligible&(r<0),eligible&(r>0)
    print("candidate",shape(down),shape(up))
    fs = [(r.abs().to_numpy(),.004),(np.log(A.where(A>0).to_numpy()),.20),
          (np.log(R.where(R>0).to_numpy()),.20),(L.to_numpy(),.30)]
    held = np.zeros(len(r.columns),int)
    rows = []
    for i in range(len(r)):
        a,b = [np.where(x.iloc[i].to_numpy()&(held<=i))[0] for x in (down,up)]
        if not len(a) or not len(b):
            continue
        cost = np.zeros((len(a),len(b)))
        for f,w in fs:
            z = abs(f[i,a,None]-f[i,b])/w
            cost += np.where(z<=1,z,np.inf)
        x,y = np.where(np.isfinite(cost))
        for k in np.argsort(cost[x,y],kind="stable"):
            u,v = a[x[k]],b[y[k]]
            if held[u]<=i and held[v]<=i:
                held[u]=held[v]=i+6
                rows.append((i,u,v))
    i,u,v = np.asarray(rows,dtype=int).T
    print("matched",len(i),r.columns[u].nunique(),r.columns[v].nunique(),r.index[i].nunique())
    print("balance",[(float(f[i,u].mean()),float(f[i,v].mean())) for f,_ in fs])
    return i,u,v,R,A


def run(d):
    panel(d)
    t,s = d.eligible.axes
    i,u,v,R,A = make_pairs(d)
    common = np.ones(len(i),bool)
    rows = []
    for n in (1,5):
        z = R.shift(-n).to_numpy()*10000
        x,y = z[i,u],z[i,v]
        ok = np.isfinite(x+y)
        common &= ok
        rows.append((x,y))
        print("horizon",n,"last",sum(i+n>=len(t)),"own",np.isfinite(x).sum(),np.isfinite(y).sum(),
              np.nanmean(x),np.nanmean(y),"ctrl stocks",s[v[ok]].nunique())
        paired(t[i],s[u],x,y,"range",scale=1)
        k = A.to_numpy()*10000
        paired(t[i],s[u],x/k[i,u],y/k[i,v],"range relative A",scale=1,annual=False)
    print("common",common.sum(),s[u[common]].nunique(),s[v[common]].nunique(),t[i[common]].nunique())
    for x,y in rows:
        print("common means",x[common].mean(),y[common].mean(),(x-y)[common].mean())


if __name__=="__main__":
    run(load())
