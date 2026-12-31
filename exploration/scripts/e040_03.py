"""E040 深入 1。前第五日的局部低点是否跟随成交匹配窗口左端。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .event_paths import logbp,report,fmt,delete
from .e040_01 import relative


def sample(d):
    h = d.daily
    amount = h["amount"].astype(float)
    rel = relative(amount)
    prior = rel.shift().rolling(20).mean()
    loglevel = np.log(amount.where(amount>0)).shift().rolling(20).mean()
    trend = rel.shift().rolling(5).mean()-prior
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    now = logbp(h["close"],h["preclose"])
    sec = h["industry"].to_numpy()
    fs = [(loglevel.to_numpy(),.70),(trend.to_numpy(),.30),
          (np.log(A.where(A>0)).to_numpy(),.25),(now.to_numpy(),100.)]
    z = (rel-prior).to_numpy()
    ready = np.isfinite(z)&pd.notna(sec)
    for val,_ in fs:
        ready &= np.isfinite(val)
    e,c = ready&(z>=np.log(2)),ready&(abs(z)<=np.log(1.1))
    for tag,m in (("ready",ready),("spike",e),("regular",c)):
        print("sides",tag,m.sum(),m.any(axis=0).sum(),m.any(axis=1).sum())

    recent = rel.shift().rolling(6).mean()-prior
    assert np.isfinite(recent.to_numpy()[ready]).all()
    picks = {}
    for label,hist in (("five",[fs[1]]),("six",[(recent.to_numpy(),.30)]),("none",[])):
        f = [fs[0],*hist,*fs[2:]]
        i,u,v = match(e,c,f,6,sec)
        assert np.all(sec[i,u]==sec[i,v])
        if label=="five":
            assert len(i)==2488
        print("match",label,len(i),len(np.unique(u)),len(np.unique(v)),len(np.unique(i)))
        balance(i,u,v,[(label+" trend5",trend.to_numpy()),(label+" trend6",recent.to_numpy())])
        picks[label] = i,u,v
    return picks,rel.to_numpy(),prior.to_numpy()


def effects(d,tup,r,base,label,detail):
    i,u,v = tup
    if not len(i):
        return
    def level(n):
        j = np.minimum(i+n,len(d.eligible)-1)
        return np.array([np.where(i+n<len(d.eligible),100.*(r[j,x]-base[i,x]),np.nan) for x in (u,v)])
    def local(k,count=False):
        x,y,z = (level(k+n) for n in (-1,0,1))
        if count:
            def ind(a):
                return np.where(np.isfinite(a),100.*(a>=100*np.log(2)),np.nan)
            x,y,z = (ind(a) for a in (x,y,z))
        return y-(x+z)*.5
    pre5,pre6,post = local(-5),local(-6),local(5)
    if label=="five":
        assert abs((pre5[0]-pre5[1]).mean()+3.779)<.001
        assert abs(np.nanmean(post[0]-post[1])+.154)<.001
    for key,z in (("pre5",pre5),("pre6",pre6),("edge",pre5-pre6),
                  ("level5",level(5)),("local",post),("change",post-pre5),("count",local(5,True))):
        if not detail and key in ("level5","count"):
            continue
        name = label+" "+key
        full = detail and key in ("pre5","pre6","edge","local","change")
        ok = report(d,i,u,v,*z,name,detail=full,annual=detail)
        if full and ok.any():
            print("week",name,fmt(*delete((z[0]-z[1])[ok],d.eligible.index[i[ok]].to_period("W").asi8)))
        if key in ("pre5","pre6") and detail:
            print("terms",name,fmt(*[(level(n)[0]-level(n)[1]).mean()
                for n in ((-6,-5,-4) if key=="pre5" else (-7,-6,-5))]))


def run(d):
    panel(d)
    picks,r,base = sample(d)
    common = None
    for label,tup in picks.items():
        effects(d,tup,r,base,label,True)
        i,u,v = tup
        keys = set(zip(i.tolist(),u.tolist()))
        assert len(keys)==len(i)
        common = keys if common is None else common&keys
    vs = []
    for label,(i,u,v) in picks.items():
        keep = [n for n,k in enumerate(zip(i,u)) if k in common]
        idx = np.array(keep,int)
        ind = idx[np.lexsort((u[idx],i[idx]))]
        if vs:
            assert np.array_equal(i[ind],t0) and np.array_equal(u[ind],s0)
        t0,s0 = i[ind],u[ind]
        vs.append(v[ind])
        effects(d,(t0,s0,v[ind]),r,base,"same "+label,False)
    print("same events, same controls",len(common),int(((vs[0]==vs[1])&(vs[0]==vs[2])).sum()))
    visible = (t0+6<len(d.eligible))
    for sj in (s0,*vs):
        for n in (4,5,6):
            visible &= np.isfinite(r[np.minimum(t0+n,len(d.eligible)-1),sj])
    for label,v in zip(picks,vs):
        effects(d,(t0[visible],s0[visible],v[visible]),r,base,"joint "+label,False)


if __name__=="__main__":
    run(load(industry=True))
