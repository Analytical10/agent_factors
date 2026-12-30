"""E023. T 收盘远离当日成交均价，相近涨跌和日幅下的后续价格路径。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,segments,report,fmt,logbp
from .e002_01 import relative
from .e020_02 import residual


def price_data(d):
    h = d.daily
    raw = h["raw_close"].astype(float)
    factor = raw/h["close"].astype(float)
    high,low = [h[k].astype(float)*factor for k in ("high","low")]
    amt,vol = [h[k].astype(float) for k in ("amount","volume")]
    W = 10*amt/vol
    ok = (amt>0)&(vol>0)&np.isfinite(W)&(W>=low-.01)&(W<=high+.01)
    inside = (W>=low)&(W<=high)
    print("eligible,inside,within_cent,excluded",d.eligible.to_numpy().sum(),
          inside.to_numpy().sum(),ok.to_numpy().sum(),(d.eligible&~ok).to_numpy().sum())
    R = logbp(high,low)
    A = R.shift().rolling(20).mean()
    L = relative(amt)
    r = logbp(h["close"],h["preclose"])
    dist = logbp(raw,W).where(ok)
    pos = logbp(raw,low)/R.where(R>0)
    rel = dist/R.where(R>0)
    fs = [(r,30),(np.log(R.where(R>0)),.20),(np.log(A.where(A>0)),.25),(L,.40)]
    good = ok&(R>0)&(A>0)&np.isfinite(r)&np.isfinite(L)
    a = good&(rel.abs()>=.30)&(rel.abs()<.55)
    b = good&(rel.abs()<=.08)
    print("usable,away,near",shape(good),shape(a),shape(b))
    return a,b,fs,dist,pos,R


def diagnose(d,idx,fs,dist,pos,R):
    i,u,v = idx
    if len(i)==0:
        print("no comparable pairs")
        return
    h = d.daily
    q = np.sign(dist.to_numpy()[i,u])
    balance(i,u,v,[("range",R),("ln A",fs[2][0]),("L",fs[3][0]),("raw",h["raw_close"])])
    for key,r in [("C vs W",dist),("T day",fs[0][0]),("close position",pos-.5),
                  ("T open to close",logbp(h["close"],h["open"])),
                  ("past5",logbp(h["close"].shift(),h["close"].shift(6)))]:
        x,y = [q*np.asarray(r)[i,j] for j in (u,v)]
        print(key,fmt(x.mean(),y.mean(),(x-y).mean()))
    sec = h["industry"].to_numpy()
    print("same industry",sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,q,parts=(g,p),groups=[("above",q>0),("below",q<0)])
    for nm,w in [("gap",g),("post",p)]:
        r = residual(w,sec)
        report(d,i,u,v,q*r[i,u],q*r[i,v],"sector "+nm,annual=nm=="post",detail=nm=="post")


def run(d):
    panel(d)
    a,b,fs,dist,pos,R = price_data(d)
    diagnose(d,match(a,b,fs,1),fs,dist,pos,R)


if __name__=="__main__":
    run(load(raw=True,industry=True))
