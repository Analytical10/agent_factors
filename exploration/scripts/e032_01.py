"""E032. 09:25 成交份额相对自身常态上移，开盘跳空方向有无额外延续。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report,fmt
from .e002_01 import relative
from .e020_02 import residual


def opening(d):
    h = d.daily
    t,s = d.eligible.axes
    raw = h["raw_close"].astype(float)
    op = (h["open"].astype(float)*raw/h["close"].astype(float)).to_numpy()
    # 历史份额保留真实零成交，正成交但价格不符的观测留空。
    z = np.full(op.shape,np.nan)
    cash = np.full(op.shape,np.nan)
    counts = np.zeros(6,dtype=int)
    missing = []
    for k,date in enumerate(t):
        try:
            m = d.minutes(date)
        except FileNotFoundError:
            missing.append(str(date.date()))
            continue
        j = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        ix = m["close"].index
        assert all(x.columns.equals(s[j]) and x.index.equals(ix) for x in m.values())
        minute = np.asarray(ix.hour*60+ix.minute)
        assert len(ix)==241 and minute[0]==565 and minute[1]==570 and minute[-1]==899
        p,v,a = (m[f].to_numpy(float) for f in ("close","volume","amount"))
        total = a.sum(axis=0)
        good = (np.isfinite(total)&(total>0)&(a>=0).all(axis=0)&(v>=0).all(axis=0)
                &np.isfinite(v).all(axis=0)&(abs(p[-1]-raw.iloc[k].to_numpy()[j])<=.0002))
        zero = good&(a[0]==0)&(v[0]==0)
        trade = good&(a[0]>0)&(v[0]>0)&(p[0]>0)
        verified = trade&(abs(p[0]-op[k,j])<=.001)
        use = zero|verified
        z[k,j[use]] = a[0,use]/total[use]
        cash[k,j[use]] = a[0,use]
        counts += [len(j),good.sum(),zero.sum(),trade.sum(),verified.sum(),use.sum()]
        if (k+1)%100==0:
            print("read",k+1,len(t),counts.tolist(),flush=True)
    print("dates,missing,eligible,good,zero,trade,verified,kept",len(t),missing,counts.tolist())
    return [pd.DataFrame(x,index=t,columns=s) for x in (z,cash)]


def inputs(d,share,cash):
    h = d.daily
    C = h["close"]
    gap,body = logbp(h["open"],C.shift()),logbp(C,h["open"])
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    L = relative(h["amount"])
    med = share.shift().rolling(20).median()
    ratio = share/med.where(med>0)
    prev = cash.shift().rolling(20).median()
    relcash = cash/prev.where(prev>0)
    ready = ((gap.abs()>=50)&(gap.abs()<200)&(A>0)&np.isfinite(L+body+ratio)
             &(share>0)&(med>0))
    a,b = ready&(ratio>=2),ready&(ratio>=.8)&(ratio<=1.25)
    print("baseline,ready,twice,normal",shape(med>0),shape(ready),shape(a),shape(b))
    assert np.isfinite(relcash.where(ready).to_numpy()[ready.to_numpy()]).all()
    fs = [(gap,20),(body,80),(np.log(med.where(med>0)),.5),
          (np.log(A.where(A>0)),.30),(L,.45)]
    extra = {"baseline pct":100*med,"actual pct":100*share,"ln ratio":np.log(ratio.where(ratio>0)),
             "ln cash change":np.log(relcash.where(relcash>0)),"T price":h["raw_close"],
             "ln mv":np.log(h["float_mv"].astype(float).where(h["float_mv"]>0))}
    return a,b,fs,extra


def check(d,idx,fs,extra,share):
    i,u,v = idx
    if len(i)==0:
        print("no paired observations")
        return
    h = d.daily
    C = h["close"]
    q = np.sign(fs[0][0].to_numpy()[i,u])
    assert np.array_equal(q,np.sign(fs[0][0].to_numpy()[i,v]))
    balance(i,u,v,list(extra.items())+[("ln A",fs[3][0]),("activity",fs[4][0])])
    for lab,f in [("prior5",logbp(C.shift(),C.shift(6))),
                  ("T gap",fs[0][0]),("T body",fs[1][0]),("T whole",fs[0][0]+fs[1][0])]:
        x,y = [q*np.asarray(f)[i,j] for j in (u,v)]
        print(lab,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    sec = h["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    for label,f in [("gap",g),("post",p)]:
        r = residual(f,sec)
        report(d,i,u,v,q*r[i,u],q*r[i,v],"sector "+label,annual=label=="post")
    z = 100*share.shift(-1).to_numpy()
    report(d,i,u,v,z[i,u],z[i,v],"next share pct")


def run(d):
    panel(d)
    share,cash = opening(d)
    a,b,fs,extra = inputs(d,share,cash)
    check(d,match(a,b,fs,1),fs,extra,share)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
