"""E040。放量后的局部周度重复与日历错位。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .event_paths import logbp,report,delete,fmt


def relative(x):
    # 剔除本股的等权对数均值。每个交易日只在有效的合格股间计算。
    loga = np.log(x.where(x>0))
    n = loga.count(axis=1)
    other = loga.rsub(loga.sum(axis=1),axis=0).div((n-1).where(n>1),axis=0)
    return loga-other


def design(d):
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
    i,u,v = match(e,c,fs,6,sec)
    if len(i):
        balance(i,u,v,[(key,x[0]) for key,x in zip(("level","recent","A","today"),fs)])
        assert np.all(sec[i,u]==sec[i,v])
        print("paired",len(i),len(np.unique(u)),len(np.unique(v)),len(np.unique(i)))
    return i,u,v,rel.to_numpy(),prior.to_numpy()


def timepoints(d,i):
    t = d.eligible.index
    exact = t.get_indexer(t[i]+pd.Timedelta(days=7))
    e = (exact>=0)
    shift = np.where(e,exact-i,0)
    assert not e.any() or (shift[e].min()>=1 and shift[e].max()<=5)
    boundary = (t[i]+pd.Timedelta(days=7)>t[-1])
    days5 = np.where(i+5<len(t),(t[np.minimum(i+5,len(t)-1)]-t[i]).days,-1)
    print("week shift and obs",list(zip(*[a.tolist() for a in np.unique(shift,return_counts=True)])))
    print("not trading or tail",np.sum(~e&~boundary),boundary.sum(),"5th valid",np.sum(days5>0))
    normal = shift==5
    moved = e&~normal&(shift>=2)
    print("shift 1 excluded",int(np.sum(shift==1)))
    assert np.array_equal(normal,days5==7)
    assert (shift[moved]<=4).all()
    return normal,moved,shift,days5


def measure(d,groups,r,base,show=True):
    i,u,v = groups
    size = len(d.eligible)
    def obs(n):
        j = np.broadcast_to(i+n,i.shape)
        ok = (j>=0)&(j<size)
        k = np.clip(j,0,size-1)
        return np.asarray([np.where(ok,100.*(r[k,a]-base[i,a]),np.nan) for a in (u,v)])
    def spike(z):
        return np.where(np.isfinite(z),100.*(z>=100*np.log(2.)),np.nan)
    def printobs(label,z,mask=None,annual=True,detail=True):
        mask = np.ones(len(i),bool) if mask is None else mask
        if not mask.any():
            return
        ok = report(d,i[mask],u[mask],v[mask],*z[:,mask],label,annual=annual,detail=detail)
        if detail and ok.any():
            dates = d.eligible.index[i[mask][ok]]
            print("week deletion",label,fmt(*delete((z[0,mask]-z[1,mask])[ok],dates.to_period("W").asi8)))
    normal,moved,shift,days5 = timepoints(d,i)
    def contrasts(mid):
        l,m,r0 = [obs(mid+x) for x in (-1,0,1)]
        a,b,c = map(spike,(l,m,r0))
        return m-(l+r0)*.5,b-(a+c)*.5
    if show:
        printobs("anchor",obs(0),annual=False,detail=False)
        for n in (4,5,6):
            val = obs(n)
            print("censor",n,int((i+n>=size).sum()))
            printobs("level"+str(n),val,detail=False)
            printobs("freq"+str(n),spike(val),detail=False)
    main,rep = contrasts(5)
    pre,rep0 = contrasts(-5)
    week,ws = contrasts(shift)
    for title,x in (("local",main),("count",rep),("pre",pre),("precount",rep0)):
        printobs(title,x)
    printobs("change",main-pre)
    printobs("rechange",rep-rep0)
    for tag,sel in (("normal",normal),("delayed",(days5>0)&~normal),
                    ("both",moved),("date",moved)):
        for label,vals in (("local",week if tag=="date" else main),("count",ws if tag=="date" else rep)):
            printobs(tag+" "+label,vals,sel)
    for label,x,y in (("level",week,main),("freq",ws,rep)):
        both = moved&np.isfinite(x+y).all(axis=0)
        printobs("week "+label,x,both,annual=False,detail=False)
        printobs("trade "+label,y,both,annual=False,detail=False)
        printobs("weekMinusTrade "+label,x-y,both)
    complete = np.isfinite(main).all(axis=0)
    for n in (4,5,6):
        val = obs(n)
        printobs("common"+str(n),val,complete,annual=False,detail=False)
        printobs("commonfreq"+str(n),spike(val),complete,annual=False,detail=False)


def run(d):
    panel(d)
    i,u,v,r,base = design(d)
    if len(i):
        measure(d,(i,u,v),r,base)


if __name__=="__main__":
    run(load(industry=True))
