"""E018. 靠近过去六十日收盘极值，当日放量与是否刚越过的关系。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired,shape
from .e002_01 import relative


def inputs(d):
    h = d.daily
    c = h["close"].astype(float)
    y = np.log(c/h["preclose"])
    R = np.log(h["high"].astype(float)/h["low"])
    A = R.shift().rolling(20).mean()
    L = relative(h["amount"])
    return c,y,R,A,L


def pair(d,sign,c,y,R,A,L):
    # 当前与历史比较都使用同一条复权收盘序列。
    history = c.shift().rolling(60)
    level = history.max() if sign==1 else history.min()
    gap = sign*np.log(c/level)
    pre = sign*np.log(c.shift()/level)
    ready = ((pre<=-.002)&(sign*y>0)&(R>0)&(A>0)&np.isfinite(L))
    active = ready&(gap>=.0001)&(gap<=.0075)
    control = ready&(gap<=-.0001)&(gap>=-.0075)
    fs = [(y.to_numpy(),.006),(np.log(A.to_numpy()),.25),
          (np.log(R.where(R>0).to_numpy()),.30)]
    print("candidate",sign,shape(active),shape(control))
    until = np.zeros(c.shape[1],int)
    triples = []
    for i in range(len(c)):
        a,b = [np.where(x.iloc[i].to_numpy()&(until<=i))[0] for x in (active,control)]
        if not len(a) or not len(b):
            continue
        dist = np.zeros((len(a),len(b)))
        for f,w in fs:
            z = abs(f[i,a,None]-f[i,b])/w
            dist += np.where(z<=1,z,np.inf)
        x,z = np.where(np.isfinite(dist))
        for k in np.argsort(dist[x,z],kind="stable"):
            u,v = a[x[k]],b[z[k]]
            if until[u]<=i and until[v]<=i:
                until[u]=until[v]=i+6
                triples.append((i,u,v))
    i,u,v = np.asarray(triples,dtype=int).T
    print("paired",len(i),c.columns[u].nunique(),c.columns[v].nunique(),c.index[i].nunique())
    for label,g in (("gap",gap),("pre",pre),("y",y),("A",A),("R",R)):
        f = g.to_numpy()
        print(label,1e4*f[i,u].mean(),1e4*f[i,v].mean())
    return i,u,v


def run(d):
    panel(d)
    c,y,R,A,L = inputs(d)
    for sign in (1,-1):
        i,u,v = pair(d,sign,c,y,R,A,L)
        for key,z in (("amount",L),("volume",relative(d.daily["volume"]))):
            f = z.to_numpy()
            paired(c.index[i],c.columns[u],f[i,u],f[i,v],key,annual=key=="amount")


if __name__=="__main__":
    run(load())
