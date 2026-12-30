"""E027. 同股相邻反向分钟的每笔成交金额差及次日开盘后变化。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,report,logbp,segments
from .e020_02 import residual
from .e002_01 import relative


def minute_pairs(d,ids):
    t,s = d.eligible.axes
    fields = ["n","amt_diff","cnt_diff","size_diff","move_diff","u_first","clip_size","bar_mean"]
    data = {f:np.full(d.eligible.shape,np.nan) for f in fields}
    first = np.r_[11:111:2,131:231:2]
    seen = active = invalid = turns = 0
    missing = []
    for r,k in enumerate(ids):
        try:
            m = d.minutes(t[k],extra=("count",))
        except FileNotFoundError:
            missing.append(str(t[k].date()))
            continue
        c = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        idx = m["close"].index
        assert all(z.columns.equals(s[c]) and z.index.equals(idx) for z in m.values())
        minute = np.asarray(idx.hour*60+idx.minute)
        assert (len(idx)==241 and np.array_equal(minute[1:121],np.arange(570,690))
                and np.array_equal(minute[121:],np.arange(780,900)))
        p,v,a,n = (m[f].to_numpy(float) for f in ("close","volume","amount","count"))
        pos = np.isfinite(p+v+a)&(p>0)&(v>0)&(a>0)
        count = np.isfinite(n)&(n>0)&(n<=v)&(n==np.rint(n))
        i,j,h = first-1,first,first+1
        trade = pos[i]&pos[j]&pos[h]
        good = trade&count[j]&count[h]
        turns0 = (p[j]-p[i])*(p[h]-p[j])<0
        ok = good&turns0
        seen += trade.size
        active += trade.sum()
        invalid += (trade&~good).sum()
        turns += ok.sum()
        up = np.where(p[j]>p[i],1.,-1.)
        N = ok.sum(axis=0)
        def avg(x):
            return np.where(ok,x,0).sum(axis=0)/np.where(N>0,N,np.nan)
        with np.errstate(divide="ignore",invalid="ignore"):
            ad = up*np.log(a[j]/a[h])
            nd = up*np.log(n[j]/n[h])
            move = up*(abs(np.log(p[j]/p[i]))-abs(np.log(p[h]/p[j])))*10000
            level = .5*(np.log(a[j]/n[j])+np.log(a[h]/n[h]))
        values = [N,avg(ad),avg(nd),avg(ad-nd),avg(move),avg(up>0),
                  avg(np.clip(ad-nd,-1,1)),avg(level)]
        for f,x in zip(fields,values):
            data[f][k,c] = x
        if (r+1)%50==0:
            print("read",r+1,len(ids),"pairs",turns,flush=True)
    print("minute dates,missing,slots,traded,invalid count,opposite",
          len(ids),missing,seen,active,invalid,turns)
    return {k:pd.DataFrame(x,index=t,columns=s) for k,x in data.items()}


def candidates(d,m):
    h = d.daily
    raw = h["raw_close"].astype(float)
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    D = logbp(h["close"],h["close"].shift())
    L = relative(h["amount"])
    mv = h["float_mv"].astype(float).shift()
    size = m["size_diff"]
    ready = ((R>0)&(A>0)&(mv>0)&(raw>0)&np.isfinite(D)&np.isfinite(L)&(m["n"]>=12))
    a,b = ready&(size>=.15),ready&(size<=-.15)
    print("12+,ready,up larger,down larger",shape(m["n"]>=12),shape(ready),shape(a),shape(b))
    fs = [(D,40),(np.log(R.where(R>0)),.25),(np.log(A.where(A>0)),.3),
          (np.log(raw.where(raw>0)),.45),(L,.4),(np.log(mv.where(mv>0)),.9)]
    return a,b,fs


def check(d,idx,m,fs):
    h = d.daily
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    C = h["close"]
    balance(i,u,v,list(m.items())+list(zip(["daily","range","normal","price","activity","size"],
            [z[0] for z in fs[:6]]))+[("prev5",logbp(C.shift(),C.shift(6))),
            ("T gap",logbp(h["open"],C.shift())),("T body",logbp(C,h["open"]))])
    sec = h["industry"].to_numpy()
    print("same industry",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,1,parts=(g,p))
    for label,z in [("gap",g),("post",p)]:
        w = residual(z,sec)
        report(d,i,u,v,w[i,u],w[i,v],"sector "+label,annual=label=="post")


def run(d):
    panel(d)
    m = minute_pairs(d,np.arange(0,len(d.eligible),4))
    a,b,fs = candidates(d,m)
    check(d,match(a,b,fs,1),m,fs)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
