"""E033. 同一行业内的孤立相对变动与历史同向关系，观察未随动同行。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .event_paths import logbp,paths,segments,report,delete,fmt
from .e002_01 import relative
from .paired import panel,shape
from .daily_pairs import match,balance


def relative_moves(d):
    h = d.daily
    sec = h["industry"].to_numpy()
    r = logbp(h["close"],h["close"].shift()).to_numpy()
    rel = np.full(r.shape,np.nan)
    for t,row in enumerate(sec):
        codes,labels = pd.factorize(row)
        valid = (codes>=0)&np.isfinite(r[t])
        u,x = codes[valid],r[t,valid]
        n = np.bincount(u,minlength=len(labels))
        sx = np.bincount(u,weights=x,minlength=len(labels))
        rest = len(x)-n
        other = (x.sum()-sx)/np.maximum(rest,1)
        rel[t,valid] = np.where(rest[u]>=150,x-other[u],np.nan)
    return rel,sec


def links(d):
    rel,sec = relative_moves(d)
    leader = np.full(sec.shape,-1,int)
    common = np.full(sec.shape,np.nan)
    blocked = {}
    tallies = np.zeros(4,int)
    for t in range(61,len(rel)):
        g,labels = pd.factorize(sec[t])
        valid = (g>=0)&np.isfinite(rel[t])
        idx = np.flatnonzero(valid)
        shock = idx[abs(rel[t,idx])>=300]
        n = np.bincount(g[idx],minlength=len(labels))
        m = np.bincount(g[shock],minlength=len(labels))
        for k in np.flatnonzero((n>=10)&(m==1)):
            j = shock[g[shock]==k][0]
            if abs(rel[t,j])>=700:
                continue
            tallies[0] += 1
            name = labels[k]
            if blocked.get(name,-1)>=t:
                continue
            if not ((sec[t-60:t,j]==name).all() and np.isfinite(rel[t-60:t,j]).all()):
                continue
            tallies[1] += 1
            blocked[name] = t+1
            close = idx[(g[idx]==k)&(abs(rel[t,idx])<=120)]
            tallies[2] += len(close)
            history = rel[t-60:t,close]
            ok = (sec[t-60:t,close]==name).all(axis=0)&np.isfinite(history).all(axis=0)
            x = close[ok]
            tallies[3] += len(x)
            if len(x):
                leader[t,x] = j
                common[t,x] = (history[:,ok]*rel[t-60:t,j,None]>0).sum(axis=0)
    print("qualifying shocks,retained,quiet,history",tallies.tolist(),flush=True)
    return rel,sec,leader,common


def inputs(d):
    rel,sec,leader,common = links(d)
    h = d.daily
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    L = relative(h["amount"])
    V = h["float_mv"].astype(float).shift()
    ready = (A>0)&(V>0)&np.isfinite(L)&(leader>=0)
    a,b = ready&(common>=39),ready&(common<=30)
    print("ready,frequent,ordinary",shape(ready),shape(a),shape(b))
    fs = [(rel,50),(np.log(A.where(A>0)),.30),(np.log(V.where(V>0)),.90),(L,.55)]
    return a,b,fs,rel,sec,leader,common


def check(d,idx,fs,rel,sec,leader,common):
    i,u,v = idx
    if not len(i):
        print("empty")
        return
    t = d.eligible.index
    j = leader[i,u]
    assert np.all((j>=0)&(j==leader[i,v])) and np.all(sec[i,u]==sec[i,v])
    assert np.all((j!=u)&(j!=v))
    q = np.sign(rel[i,j])
    h = d.daily
    C = h["close"]
    print("shocks,sources,industries,avg abs",len(set(zip(i,j))),len(set(j)),
          len(set(sec[i,u])),fmt(abs(rel[i,j]).mean()))
    balance(i,u,v,[("past same",common),("normal",fs[1][0]),("size",fs[2][0]),
                   ("activity",fs[3][0]),("price",h["raw_close"])])
    for lab,f in [("rel",rel),("prior5",logbp(C.shift(),C.shift(6))),
                  ("T gap",logbp(h["open"],C.shift())),("T body",logbp(C,h["open"]))]:
        x,y = [q*np.asarray(f)[i,a] for a in (u,v)]
        print(lab,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    g,p = segments(d)
    ok = paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    if ok.any():
        z = q[ok]*(p[i[ok],u[ok]]-p[i[ok],v[ok]])
        for lab,k in [("shock",i[ok]*len(C.columns)+j[ok]),("source",j[ok]),
                      ("sector",pd.factorize(sec[i[ok],u[ok]])[0])]:
            table = pd.Series(z).groupby(k).mean()
            print(lab,"n positive mean leave",len(table),sum(table>0),fmt(table.mean(),*delete(z,k)))


def run(d):
    panel(d)
    a,b,fs,rel,sec,leader,common = inputs(d)
    check(d,match(a,b,fs,1,sec),fs,rel,sec,leader,common)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
