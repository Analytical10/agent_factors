"""E021. 用互斥股票识别行业共同冲击，比较同行的当日反应与次日收敛。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,logbp,fmt,delete


def sector_move(r,industry,ref,minsize=6):
    # 只从识别组计算，同市场基准中还要排除整个行业。
    vals = np.asarray(r,float)
    inds = np.asarray(industry)
    excess = np.full(vals.shape,np.nan)
    move = np.full(vals.shape,np.nan)
    broad = np.full(vals.shape,np.nan)
    for j,x in enumerate(vals):
        ix,labels = pd.factorize(inds[j])
        n = len(labels)
        ok = (ix>=0)&np.isfinite(x)&ref
        ids = ix[ok]
        numbers = np.bincount(ids,minlength=n)
        sums = np.bincount(ids,weights=x[ok],minlength=n)
        rest = ok.sum()-numbers
        outside = (x[ok].sum()-sums)/np.maximum(rest,1)
        jump = sums/np.maximum(numbers,1)-outside
        valid = (numbers>=minsize)&(rest>=150)
        same = np.sign(jump[ids])*(x[ok]-outside[ids])>0
        frac = np.bincount(ids,weights=same.astype(float),minlength=n)/np.maximum(numbers,1)
        a = (ix>=0)&np.isfinite(x)
        if not a.any():
            continue
        a &= valid[ix]
        excess[j,a] = x[a]-outside[ix[a]]
        move[j,a] = jump[ix[a]]
        broad[j,a] = frac[ix[a]]
    return excess,move,broad


def inputs(d,parity=0):
    t,s = d.eligible.axes
    h = d.daily
    ref = np.array([int(code[5])%2==parity for code in s])
    ind = h["industry"].to_numpy()
    r = logbp(h["close"],h["preclose"]).where(d.eligible.shift(fill_value=False))
    z,m,b = sector_move(r,ind,ref)
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    F = h["float_mv"].astype(float).shift()
    ready = ((~ref)&(A>0)&(F>0)&np.isfinite(z))
    shock = (np.abs(m)>=150)&(b>=2/3)
    rel = z/np.where(shock,m,np.nan)
    slow = ready&(rel>=-.25)&(rel<.5)
    normal = ready&(rel>=.75)&(rel<1.25)
    print("ref/test",ref.sum(),(~ref).sum(),"ready,shock,slow,normal",
          shape(ready),shape(ready&shock),shape(slow),shape(normal))
    print("shock sector-days",len(set(zip(np.where(shock)[0],ind[shock]))))
    fs = [(np.log(F.where(F>0)),.80),(np.log(A.where(A>0)),.30)]
    return slow,normal,fs,ind,z,m,r


def diagnose(d,idx,ind,z,m,r,fs):
    i,u,v = idx
    t,s = d.eligible.axes
    q = np.sign(m[i,u])
    assert np.array_equal(m[i,u],m[i,v])
    print("matched",len(i),"industries",pd.unique(ind[i,u]).size,
          "sector-days",len(set(zip(i,ind[i,u]))),"size",abs(m[i,u]).mean())
    balance(i,u,v,[("ln size",fs[0][0]),("ln range",fs[1][0])])
    h = d.daily
    prior = logbp(h["close"].shift(),h["close"].shift(6)).to_numpy()
    L = np.log(h["amount"].astype(float)/h["amount"].astype(float).shift().rolling(20).median()).to_numpy()
    for key,y in [("prior",prior),("excess",z),("raw",r.to_numpy()),("volume",L)]:
        a,b = (q*y[i,j] if key!="volume" else y[i,j] for j in (u,v))
        print(key,fmt(a.mean(),b.mean(),(a-b).mean()))
    ok = paths(d,i,u,v,q,groups=[("positive",q>0),("negative",q<0)])
    if ok.any():
        post = logbp(d.after("close",1),d.after("open",1)).to_numpy()
        x = (q*(post[i,u]-post[i,v]))[ok]
        sec = ind[i[ok],u[ok]]
        table = pd.Series(x).groupby([i[ok],sec]).mean()
        means = pd.Series(x).groupby(sec).mean()
        print("sector day and industry",len(table),fmt(table.mean()),len(means),
              (means>0).sum(),fmt(means.mean()),"leave sector",fmt(*delete(x,pd.factorize(sec)[0])))


def run(d):
    panel(d)
    slow,normal,fs,ind,z,m,r = inputs(d)
    idx = match(slow,normal,fs,1,ind)
    if not len(idx[0]):
        print("none")
        return
    diagnose(d,idx,ind,z,m,r,fs)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
