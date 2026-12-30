"""E024. T 收盘重新入池，同一 T−2 至 T 区间位移下的后续路径。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,segments,report,fmt,logbp
from .e020_02 import residual


def sets(d):
    h = d.daily
    c = h["close"].astype(float)
    two = logbp(c,c.shift(2))
    R = logbp(h["high"],h["low"])
    A = R.shift(2).rolling(20).mean()
    mv = h["float_mv"].astype(float).shift(2)
    ref = h["amount"].astype(float).shift(2).rolling(20).median()
    L = np.log(h["amount"].astype(float)/ref)
    before = d.eligible.shift(1,fill_value=False)
    ready = (A>0)&(mv>0)&(R>0)&np.isfinite(L)&np.isfinite(two)
    ev = ready&~before
    amp = (two.abs()>=300)&(two.abs()<1200)
    a,b = ev & amp,ready & before & amp
    print("ready,returning,chosen,present",shape(ready),shape(ev),shape(a),shape(b))
    fs = [(two,100),(np.log(mv.where(mv>0)),.80),(np.log(A.where(A>0)),.3),
          (np.log(R.where(R>0)),.35)]
    return a,b,fs,two,L


def follow(d,idx,fs,two,L):
    i,u,v = idx
    t,s = d.eligible.axes
    if not len(i):
        print("no pairs")
        return
    h = d.daily
    q = np.sign(two.to_numpy()[i,u])
    assert np.all(~d.eligible.to_numpy()[i-1,u]) and np.all(d.eligible.to_numpy()[i-1,v])
    assert q.min()>=-1 and np.array_equal(q,np.sign(two.to_numpy()[i,v]))
    balance(i,u,v,[("log size",fs[1][0]),("ln A",fs[2][0]),("ln R",fs[3][0]),("L",L)])
    hist = logbp(h["close"].shift(2),h["close"].shift(7))
    body = logbp(h["close"],h["open"])
    for name,f in [("prior5",hist),("two",two),("T body",body)]:
        x,y = [q*f.to_numpy()[i,j] for j in (u,v)]
        print(name,fmt(x.mean(),y.mean(),(x-y).mean()))
    g,p = segments(d)
    sec = h["industry"].to_numpy()
    paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    for label,f in [("gap",g),("post",p)]:
        r = residual(f,sec)
        report(d,i,u,v,q*r[i,u],q*r[i,v],"sector "+label,annual=label=="post")
    print("common sector",(sec[i,u]==sec[i,v]).sum())


def run(d):
    panel(d)
    a,b,fs,two,L = sets(d)
    follow(d,match(a,b,fs,3),fs,two,L)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
