"""E028. 同一日高低点分属不同半场，比较先高后低与先低后高。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,segments,report,logbp
from .e020_02 import residual
from .e002_01 import relative


def timing(d,ids):
    t,s = d.eligible.axes
    raw = d.daily["raw_close"].to_numpy(float)
    cols = ("order","span","position","recovery","last30","am","pm","lateamt","ties")
    data = {k:np.full(d.eligible.shape,np.nan) for k in cols}
    total = complete = split = shared = 0
    missing = []
    for no,k in enumerate(ids):
        try:
            m = d.minutes(t[k])
        except FileNotFoundError:
            missing.append(str(t[k].date()))
            continue
        idx = m["close"].index
        minute = np.asarray(idx.hour*60+idx.minute)
        assert (len(idx)==241 and np.array_equal(minute[1:121],np.arange(570,690))
                and np.array_equal(minute[121:],np.arange(780,900)) and minute[210]==869)
        j = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        assert all(z.columns.equals(s[j]) and z.index.equals(idx) for z in m.values())
        p,v,a = (m[f].to_numpy(float) for f in ("close","volume","amount"))
        c = np.rint(p*100)
        ok = (np.isfinite(p+v+a)&(p>0)&(v>0)&(a>0)&(abs(c-p*100)<=.02))
        valid = ok[1:238].all(axis=0)&ok[-1]&(abs(c[-1]-raw[k,j]*100)<=.02)
        z = c[:,valid]
        ma,mi = z[1:121].max(axis=0),z[1:121].min(axis=0)
        pa,pi = z[121:238].max(axis=0),z[121:238].min(axis=0)
        high,low = np.maximum(ma,pa),np.minimum(mi,pi)
        HL,LH = (ma>pa)&(mi>pi),(ma<pa)&(mi<pi)
        order = HL.astype(int)-LH.astype(int)
        span = 10000*np.log(high/low)
        pos = 10000*np.log(z[-1]/low)/np.where(span>0,span,np.nan)
        rec = 10000*np.log(z[-1]/np.where(HL,pi,pa))
        def ret(h,l):
            return 10000*np.log(z[h]/z[l])
        endamt = a[211:,valid].sum(axis=0)/a[:,valid].sum(axis=0)
        ties = ((z[1:238]==high).sum(axis=0)>1)|((z[1:238]==low).sum(axis=0)>1)
        for tag,f in zip(cols,[order,span,pos,rec,ret(-1,210),ret(120,1),ret(237,121),endamt,ties]):
            data[tag][k,j[valid]] = f
        total += len(j)
        complete += valid.sum()
        shared += ((ma==pa)|(mi==pi)).sum()
        split += (HL|LH).sum()
        if (no+1)%60==0:
            print("read",no+1,len(ids),total,complete,split,flush=True)
    print("dates,missing,total,complete,crosshalf ties,split",len(ids),missing,
          total,complete,shared,split)
    return {k:pd.DataFrame(f,index=t,columns=s) for k,f in data.items()}


def inputs(d,m):
    h = d.daily
    C = h["close"]
    gap,body = logbp(h["open"],C.shift()),logbp(C,h["open"])
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    R,P = m["span"],m["position"]
    L = relative(h["amount"])
    ready = ((m["order"]!=0)&np.isfinite(m["order"])&(A>0)&(R>0)&(P>=.2)&(P<=.8)
             &np.isfinite(gap+body+L))
    a,b = ready&(m["order"]>0),ready&(m["order"]<0)
    print("usable,high-low,low-high",shape(ready),shape(a),shape(b))
    fs = [(gap,50),(body,40),(P,.15),(np.log(R.where(R>0)),.25),
          (np.log(A.where(A>0)),.3),(L,.4)]
    return a,b,fs


def check(d,idx,m,fs):
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    h = d.daily
    C = h["close"]
    balance(i,u,v,list(m.items())+[("prior5",logbp(C.shift(),C.shift(6))),
        ("gap T",fs[0][0]),("body T",fs[1][0]),("r T",fs[0][0]+fs[1][0]),
        ("ln A",fs[4][0]),("activity",fs[5][0]),("price",h["raw_close"]),
        ("ln mv",np.log(h["float_mv"].where(h["float_mv"]>0)))])
    sec = h["industry"].to_numpy()
    print("same industry",sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,1,parts=(g,p))
    for label,z in [("gap",g),("post",p)]:
        w = residual(z,sec)
        report(d,i,u,v,w[i,u],w[i,v],"sector "+label,annual=label=="post")


def run(d):
    panel(d)
    m = timing(d,np.arange(0,len(d.eligible),3))
    a,b,fs = inputs(d,m)
    check(d,match(a,b,fs,1),m,fs)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
