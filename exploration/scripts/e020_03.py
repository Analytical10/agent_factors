"""E020. 保留已选一端，更换另一端配对时取消金额相近约束。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e020_01 import make_pairs,relative
from .e020_02 import residual


def reassign(i,pool,fixed,fs):
    lock = np.zeros(pool.shape[1],int)
    result = np.full(len(i),-1)
    for k in np.unique(i):
        ids = np.flatnonzero(i==k)
        a,b = fixed[ids],np.flatnonzero(pool[k]&(lock<=k))
        cost = np.zeros((len(a),len(b)))
        for f,w in fs:
            z = abs(f[k,a,None]-f[k,b])/w
            cost += np.where(z<=1,z,np.inf)
        x,y = np.where(np.isfinite(cost))
        for j in np.argsort(cost[x,y],kind="stable"):
            slot,ctrl = ids[x[j]],b[y[j]]
            if result[slot]<0 and lock[ctrl]<=k:
                result[slot] = ctrl
                lock[ctrl] = k+6
    return result


def run(d):
    panel(d)
    t,s = d.eligible.axes
    i,u,v,R,A = make_pairs(d)
    h = d.daily
    r = np.log(h["close"].astype(float)/h["preclose"])
    L = relative(h["amount"]).to_numpy()
    eligible = ((A>0)&(R>0)&np.isfinite(L)&(r.abs()>=.02)&(r.abs()<.05)).to_numpy()
    fs = [(r.abs().to_numpy(),.004),(np.log(A.where(A>0).to_numpy()),.20),
          (np.log(R.where(R>0).to_numpy()),.20)]
    z = R.to_numpy()*10000
    e = residual(z,h["industry"].to_numpy())
    for sign,p,q in [(1,u,v),(-1,v,u)]:
        w = reassign(i,pool=eligible&(r.to_numpy()*sign>0),fixed=p,fs=fs)
        print("fixed down" if sign==1 else "fixed up",np.sum(w>=0),"same",np.sum(w==q))
        j = np.minimum(i+1,len(t)-1)
        ok = (i+1<len(t))&(w>=0)
        for a in (p,q,w):
            ok &= np.isfinite(e[j,a]+e[i-1,a])
        k,x,y,b = i[ok],p[ok],q[ok],w[ok]
        print("common",len(k),*[s[vv].nunique() for vv in (x,y,b)],t[k].nunique(),"same",(y==b).sum())
        print("L",*[L[k,vv].mean() for vv in (x,y,b)])
        for label,M in (("raw",z),("resid",e)):
            for delta in (-1,1):
                a0,a1,a2 = [M[k+delta,vv] for vv in (x,y,b)]
                print(label,delta,*np.round([a0.mean(),a1.mean(),a2.mean(),sign*(a0-a1).mean(),sign*(a0-a2).mean()],3))
                if label=="resid":
                    paired(t[k],s[x],sign*(a0-a1),sign*(a0-a2),"original vs no L",scale=1)


if __name__=="__main__":
    run(load(industry=True))
