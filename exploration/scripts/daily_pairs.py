"""同日事件与互斥对照按预定容差配对，只有截至事件时点的信息参与选择。"""
import numpy as np
import pandas as pd


def match(i0,i1,features,block=1,equal=None):
    """相隔 block 个完整后续交易日，同日无放回。特征按给定顺序计算距离。"""
    a0,a1 = np.asarray(i0,bool),np.asarray(i1,bool)
    assert a0.shape==a1.shape and not np.any(a0&a1) and block>=0
    fs = [(np.asarray(x,float),z) for x,z in features]
    assert all(x.shape==a0.shape and w>0 for x,w in fs)
    if equal is not None:
        equal = np.asarray(equal)
        assert equal.shape==a0.shape
    rows = []
    until = np.zeros(a0.shape[1],int)
    for i in range(a0.shape[0]):
        u,v = [np.flatnonzero(ok[i]&(until<=i)) for ok in (a0,a1)]
        if not len(u) or not len(v):
            continue
        cost = np.zeros((len(u),len(v)))
        if equal is not None:
            valid = (pd.notna(equal[i,u,None])&pd.notna(equal[i,v])&(equal[i,u,None]==equal[i,v]))
            cost[~valid] = np.inf
        for f,w in fs:
            z = abs(f[i,u,None]-f[i,v])/w
            cost += np.where(z<=1,z,np.inf)
        x,y = np.where(np.isfinite(cost))
        for k in np.argsort(cost[x,y],kind="stable"):
            a,b = u[x[k]],v[y[k]]
            if until[a]<=i and until[b]<=i:
                rows.append((i,a,b))
                until[a]=until[b]=i+block+1
    return np.asarray(rows,dtype=int).reshape(-1,3).T


def balance(i,u,v,items):
    for name,r in items:
        a = np.asarray(r)
        x,y = a[i,u],a[i,v]
        print(name,"mean x,y,d,abs d",*np.round([np.nanmean(x),np.nanmean(y),
            np.nanmean(x-y),np.nanmean(abs(x-y))],4))
