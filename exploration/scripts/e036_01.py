"""E036. 收盘重新接近五日前的成交均价，比较旧日放量与常量。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,segments,report,fmt,logbp
from .e002_01 import relative
from .e020_02 import residual
from .missing_legs import loss


def setup(d):
    h = d.daily
    C = h["close"].astype(float)
    f = h["raw_close"].astype(float)/C
    amt,vol = [h[k].astype(float) for k in ("amount","volume")]
    w = 10*amt/vol
    ok = ((amt>0)&(vol>0)&(w>0)&np.isfinite(w)&(w>=h["low"]*f-.01)&(w<=h["high"]*f+.01))
    W = (w.where(ok)/f).shift(5)
    delta = logbp(C,W)
    prev = logbp(C.shift(),W)
    q = -np.sign(prev)
    r = logbp(C,C.shift())
    L = relative(amt)
    earlier = L.shift(5)
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    good = ((prev.abs()>=100)&(logbp(C.shift(2),W)*q<0)&(delta.abs()<=75)
            &(q*r>=50)&(q*r<=400)&np.isfinite(earlier+L)&(A>0)&(R>0))
    a = good&(earlier>=np.log(2.))
    b = good&(earlier>=np.log(.80))&(earlier<=np.log(1.25))
    print("valid W,approach,high,normal",*[shape(m) for m in (ok,good,a,b)])
    fs = [(r,65),(delta,55),(np.log(A.where(A>0)),.40),(L,.50)]
    old = logbp(C.shift(5),C.shift(6))
    attrs = [("old net",old),("old position",logbp(C.shift(5),W)),
             ("C2 minus W",logbp(C.shift(2),W)),("C1 minus W",prev),
             ("T gap",logbp(h["open"],C.shift())),("T body",logbp(C,h["open"])),
             ("T net",r),("T minus W",delta)]
    aux = [("old multiple",np.exp(earlier)),("old R",R.shift(5)),("T R",R),
           ("ln A",fs[2][0]),("T L",L),("log mv",np.log(h["float_mv"].where(h["float_mv"]>0)))]
    return a,b,fs,q,attrs,aux


def describe(d,idx,q,attrs,aux):
    i,u,v = idx
    if len(i)==0:
        print("no pairs")
        return
    s = q.to_numpy()[i,u]
    assert np.all(s==q.to_numpy()[i,v])
    balance(i,u,v,aux)
    for name,x in attrs:
        a,b = [s*x.to_numpy()[i,j] for j in (u,v)]
        assert np.isfinite(a+b).all()
        print(name,fmt(a.mean(),b.mean(),(a-b).mean(),abs(a-b).mean()))
    sec = d.daily["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,s,parts=(g,p),groups=[("up",s>0),("down",s<0)])
    for label,z in (("gap",g),("post",p)):
        loss(d,i,u,v,s,z,label)
        w = residual(z,sec)
        report(d,i,u,v,s*w[i,u],s*w[i,v],"sector "+label,annual=label=="post")


def run(d):
    panel(d)
    a,b,fs,q,attrs,aux = setup(d)
    describe(d,match(a,b,fs,5),q,attrs,aux)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
