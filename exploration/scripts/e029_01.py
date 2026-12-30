"""E029. 行业价格接近市场时，相对强弱成员的成交变化差及未参与识别者的价格。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e002_01 import relative
from .daily_pairs import match,balance
from .paired import panel,shape
from .event_paths import paths,segments,report,delete,fmt,logbp


def contexts(d,ref):
    h = d.daily
    r = logbp(h["close"],h["close"].shift()).to_numpy()
    L = relative(h["amount"]).to_numpy()
    sector = h["industry"].to_numpy()
    data = {k:np.full_like(r,np.nan) for k in ("outside","industry","spread","strong","weak","frac","n")}
    for t,row in enumerate(sector):
        u,s = pd.factorize(row)
        avail = (u>=0)&np.isfinite(r[t]+L[t])&ref
        ids,x,v = u[avail],r[t,avail],L[t,avail]
        def total(w):
            return np.bincount(ids,weights=w,minlength=len(s))
        n = total(np.ones(len(ids)))
        rest = len(ids)-n
        outside = (x.sum()-total(x))/np.maximum(rest,1)
        excess = total(x)/np.maximum(n,1)-outside
        up = (x>outside[ids]).astype(float)
        dn = (x<outside[ids]).astype(float)
        a,b = total(up),total(dn)
        strong = total(v*up)/np.maximum(a,1)
        weak = total(v*dn)/np.maximum(b,1)
        ok = (n>=8)&(rest>=150)&(a>=3)&(b>=3)
        j = np.flatnonzero((u>=0)&np.isfinite(r[t])&~ref)
        if not len(j):
            continue
        j = j[ok[u[j]]]
        for k,f in zip(data,[outside,excess,strong-weak,strong,weak,a/np.maximum(n,1),n]):
            data[k][t,j] = f[u[j]]
    return data,r,L,sector


def inputs(d,parity=0):
    t,s = d.eligible.axes
    h = d.daily
    ref = np.array([int(c[5])%2==parity for c in s])
    m,r,L,sec = contexts(d,ref)
    F = h["float_mv"].astype(float).shift()
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    ready = (np.isfinite(m["industry"]+r+L)&(F>0)&(A>0))
    calm = ready&(abs(m["industry"])<=60)&(abs(r-m["outside"])<=100)
    a,b = calm&(m["spread"]>=.20),calm&(m["spread"]<=-.20)
    print("ref,others",ref.sum(),(~ref).sum(),"ready,calm,strong active,weak active",
          shape(ready),shape(calm),shape(a),shape(b))
    for k in [a,b]:
        t0,c = np.where(k)
        print("candidate industry days",len(set(zip(t0,sec[t0,c]))))
    fs = [(r,40),(m["industry"],40),(L,.45),(np.log(F.where(F>0)),.9),
          (np.log(A.where(A>0)),.3)]
    return a,b,m,fs,sec


def check(d,idx,m,fs,sec):
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    h = d.daily
    assert np.all(sec[i,u]!=sec[i,v])
    C = h["close"]
    balance(i,u,v,list(m.items())+list(zip(["r","sector","L","ln size","ln A"],[z[0] for z in fs[:5]]))
            +[("prev5",logbp(C.shift(),C.shift(6))),("T gap",logbp(h["open"],C.shift())),
              ("T body",logbp(C,h["open"]))])
    g,p = segments(d)
    ok = paths(d,i,u,v,1,parts=(g,p))
    for j in [u,v]:
        print("industry,days",pd.unique(sec[i,j]).size,len(set(zip(i,sec[i,j]))))
        a = sec[i[ok],j[ok]]
        z = p[i[ok],u[ok]]-p[i[ok],v[ok]]
        if not len(z):
            continue
        sector = pd.Series(z).groupby(a).mean()
        byday = pd.Series(z).groupby([a,i[ok]]).mean()
        print("observed industry,n+,mean,byday,mean",len(sector),sum(sector>0),
              fmt(sector.mean()),len(byday),fmt(byday.mean()))
    if ok.any():
        both = np.column_stack([sec[i[ok],k[ok]] for k in (u,v)])
        tab = pd.Series(z).groupby([i[ok],both[:,0],both[:,1]]).mean()
        leave = [z[(both!=c).all(axis=1)].mean() for c in np.unique(both)
                 if (both!=c).all(axis=1).any()]
        print("pairday mean count n+,drop one industry",fmt(tab.mean()),len(tab),
              (tab>0).sum(),fmt(min(leave),max(leave)) if leave else None)


def run(d):
    panel(d)
    a,b,m,fs,sector = inputs(d)
    check(d,match(a,b,fs,1),m,fs,sector)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
