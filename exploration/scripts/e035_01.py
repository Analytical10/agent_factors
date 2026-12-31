"""E035. 全日连续时段的每笔成交额显著缩小，检验方向与笔均量额的跨日持续。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .event_paths import logbp,segments,paths,report,fmt
from .daily_pairs import match,balance
from .paired import panel,shape
from .e020_02 import residual
from .missing_legs import loss


def collect(d):
    t,s = d.eligible.axes
    m = {key:np.full(d.eligible.shape,np.nan) for key in ("cash","shares","trades","empty")}
    count = np.zeros(5,dtype=np.int64)
    missing = []
    for k,date in enumerate(t):
        try:
            bars = d.minutes(date,extra=("count",))
        except FileNotFoundError:
            missing.append(str(date.date()))
            continue
        idx = bars["close"].index
        j = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        assert all(z.columns.equals(s[j]) and z.index.equals(idx) for z in bars.values())
        slot = np.asarray(idx.hour*60+idx.minute)
        assert (len(slot)==241 and np.array_equal(slot[1:121],np.arange(570,690))
                and np.array_equal(slot[121:],np.arange(780,900)))
        p,v,a,n = (bars[f].to_numpy(float)[1:238] for f in ("close","volume","amount","count"))
        positive = (v>0)&(a>0)
        none = (v==0)&(a==0)
        valid = np.isfinite(p+v+a)&(p>0)&(positive|none)
        good_count = np.isfinite(n)&(np.rint(n)==n)&(n<=v)&((positive&(n>0))|(none&(n==0)))
        use = (valid&good_count).all(axis=0)&positive.any(axis=0)
        count += [len(j),valid.all(axis=0).sum(),np.sum(valid&~good_count),
                  use.sum(),np.sum(use&none.any(axis=0))]
        for key,z in zip(m,[a,v,n,none]):
            m[key][k,j[use]] = z[:,use].sum(axis=0)
        if (k+1)%150==0:
            print("read",k+1,len(t),count.tolist(),flush=True)
    print("days,missing",len(t),missing)
    print("cells,base,bad count minutes,kept,any zero",count.tolist())
    return {key:pd.DataFrame(val,index=t,columns=s) for key,val in m.items()}


def inputs(d,m):
    h = d.daily
    C = h["close"]
    k = m["cash"]/m["trades"]
    shares = m["shares"]/m["trades"]
    base = k.shift().rolling(20).median()
    lotbase = shares.shift().rolling(20).median()
    ratio = k/base
    r = logbp(C,C.shift())
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    price = h["raw_close"].astype(float)
    L = np.log(m["cash"]/m["cash"].shift().rolling(20).median())
    ok = ((r.abs()>=100)&(r.abs()<300)&(A>0)&(R>0)&(price>0)&np.isfinite(ratio+L))
    a,b = ok&(ratio<=2/3),ok&(ratio>=.9)&(ratio<=1.1)
    print("moved,smaller,normal",shape(ok),shape(a),shape(b))
    fs = [(r,40),(np.log(R.where(R>0)),.25),(np.log(A.where(A>0)),.30),
          (L,.40),(np.log(base),.50),(np.log(price.where(price>0)),.60)]
    q = {"value":k,"shares":shares,"base":base,"lotbase":lotbase}
    return a,b,fs,q


def check(d,idx,fs,m,q):
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    h = d.daily
    C = h["close"]
    side = np.sign(fs[0][0].to_numpy()[i,u])
    assert np.all(side==np.sign(fs[0][0].to_numpy()[i,v]))
    balance(i,u,v,[("ratio",q["value"]/q["base"]),("share ratio",q["shares"]/q["lotbase"]),
        ("zero minutes",m["empty"]),("log trades",np.log(m["trades"])),
        ("log total",np.log(m["cash"])),("log mv",np.log(h["float_mv"].where(h["float_mv"]>0)))]
        +list(zip(["ln R","ln A","L","ln base","ln price"],[z[0] for z in fs[1:6]])))
    for name,f in [("prior5",logbp(C.shift(),C.shift(6))),("T gap",logbp(h["open"],C.shift())),
                   ("T body",logbp(C,h["open"])),("T net",fs[0][0])]:
        x,y = [side*f.to_numpy()[i,j] for j in (u,v)]
        print(name,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    sec = h["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,side,parts=(g,p),groups=[("up",side>0),("down",side<0)])
    for lab,z in [("gap",g),("post",p)]:
        loss(d,i,u,v,side,z,lab)
        r = residual(z,sec)
        report(d,i,u,v,side*r[i,u],side*r[i,v],"sector "+lab,annual=lab=="post")
    for key,base in [("value","base"),("shares","lotbase")]:
        for label,lag in [("before",1),("next",-1)]:
            f = np.log(q[key].shift(lag)/q[base]).to_numpy()
            report(d,i,u,v,f[i,u],f[i,v],label+" "+key,detail=lag<0,annual=True)
        z = np.log(q[key].shift(-1)/q[key].shift()).to_numpy()
        report(d,i,u,v,z[i,u],z[i,v],"change "+key)


def run(d):
    panel(d)
    m = collect(d)
    a,b,fs,q = inputs(d,m)
    check(d,match(a,b,fs,1),fs,m,q)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
