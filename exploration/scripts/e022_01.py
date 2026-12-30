"""E022. 尾段价格跳变后的隔夜与次日开盘后价格修复。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,logbp,report,segments,fmt
from .e002_01 import relative
from .e020_02 import residual


def collect(d,ids):
    t,s = d.eligible.axes
    z = [np.full(d.eligible.shape,np.nan) for _ in range(5)]
    missing = []
    total = used = 0
    raw = d.daily["raw_close"].astype(float).to_numpy()
    for n,k in enumerate(ids):
        try:
            bars = d.minutes(t[k])
        except FileNotFoundError:
            missing.append(str(t[k].date()))
            continue
        ts = bars["close"].index
        h = np.array(ts.hour*60+ts.minute)
        assert len(h)==241 and h[0]==565 and (h[1:121]==np.arange(570,690)).all()
        assert (h[121:]==np.arange(780,900)).all()
        j = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        assert all(f.columns.equals(s[j]) and f.index.equals(ts) for f in bars.values())
        p,v,a = [bars[f].to_numpy(float) for f in ("close","volume","amount")]
        cents = np.rint(p*100)
        valid = (np.isfinite(p+v+a)&(p>0)&(a>0)&(v>0)&(abs(cents-p*100)<=.02))
        at = np.array([866,893,896,899])-780+121
        assert (h[at]==np.array([866,893,896,899])).all()
        good = (valid[at].all(axis=0)&(np.abs(cents[-1]-raw[k,j]*100)<=.02)&
                np.isfinite(a).all(axis=0)&(a>=0).all(axis=0))
        q = cents[at][:,good]
        total += len(j)
        used += good.sum()
        out = [10000*np.log(q[3]/q[2]),q[3]-q[2],10000*np.log(q[2]/q[0]),
               10000*np.log(q[2]/q[1]),a[-3:,good].sum(axis=0)/a[:,good].sum(axis=0)]
        for f,w in zip(z,out):
            f[k,j[good]]=w
        if (n+1)%50==0:
            print("read",n+1,total,used,flush=True)
    print("dates",len(ids),"missing",missing,"pool/usable",total,used)
    return z


def candidates(d,z):
    move,tick,prior,early,share = z
    h = d.daily
    r = logbp(h["close"],h["preclose"])
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    L = relative(h["amount"])
    price = h["raw_close"].astype(float)
    eligible = np.isfinite(move)&(price>=5)&np.isfinite(r)&(A>0)&np.isfinite(L)
    a = eligible&(abs(move)>=30)&(abs(move)<80)&(abs(tick)>=3)
    b = eligible&(abs(move)<=5)
    print("ready,events,ctrl",shape(eligible),shape(a),shape(b))
    fs = [(r,40),(np.log(price.where(price>0)),.50),(np.log(A.where(A>0)),.25),(L,.35)]
    return a,b,fs


def describe(d,idx,z,fs):
    i,u,v = idx
    if not len(i):
        print("no matches")
        return
    move,tick,prior,early,share = z
    q = np.sign(move[i,u])
    print("input pairs",len(i))
    balance(i,u,v,[("log price",fs[1][0]),("ln A",fs[2][0]),("ln rel amount",fs[3][0]),
                   ("last3 share pct",100*share)])
    for name,f in [("T",np.asarray(fs[0][0])),("jump",move),("prior30",prior),
                   ("prior3",early),("T-5 to T-1",logbp(d.daily["close"].shift(),d.daily["close"].shift(6)).to_numpy())]:
        a,b = q*f[i,u],q*f[i,v]
        print(name,fmt(a.mean(),b.mean(),(a-b).mean()))
    g,p = segments(d)
    paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    sector = d.daily["industry"].to_numpy()
    for name,f in [("gap",g),("post",p)]:
        x = residual(f,sector)
        report(d,i,u,v,q*x[i,u],q*x[i,v],"sector "+name,annual=name=="post",detail=name=="post")


def run(d):
    panel(d)
    ids = np.arange(20,len(d.eligible),4)
    z = collect(d,ids)
    a,b,fs = candidates(d,z)
    describe(d,match(a,b,fs,1),z,fs)


if __name__=="__main__":
    run(load(raw=True,industry=True))
