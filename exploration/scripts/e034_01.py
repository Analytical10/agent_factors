"""E034. 盘中极端变化后收盘回撤，相近收盘与较温和极端值的对照。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report,fmt
from .e020_02 import residual
from .e002_01 import relative
from .missing_legs import loss


def inputs(d):
    h = d.daily
    C = h["close"].astype(float)
    before = C.shift()
    H = 100*(h["high"].astype(float)/before-1)
    D = 100*(1-h["low"].astype(float)/before)
    extreme = np.maximum(H,D)
    sign = np.sign(H-D)
    end = 100*(C/before-1)*sign
    retreat = extreme-end
    r = logbp(C,before)
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    L = relative(h["amount"])
    stable = abs(logbp(h["adj_factor"],h["adj_factor"].shift()))<=1
    eligible = (A>0)&np.isfinite(L+r)&stable&(np.minimum(H,D)<7.5)
    ready = eligible&(end>=1)&(end<=8)&(retreat>=1)
    a = ready&(extreme>=9.8)&(extreme<=10.2)
    b = ready&(extreme>=7.5)&(extreme<=9.5)
    print("eligible,ready,near,milder",shape(eligible),shape(ready),shape(a),shape(b))
    print("upper/lower",shape(a&(sign>0)),shape(a&(sign<0)),shape(b&(sign>0)),shape(b&(sign<0)))
    fs = [(r,100),(np.log(A.where(A>0)),.3),(L,.5)]
    m = {"extreme pct":extreme,"retreat pp":retreat,"aligned end pct":end,
         "raw price":h["raw_close"],"ln size":np.log(h["float_mv"].where(h["float_mv"]>0)),
         "ln normal":fs[1][0],"activity":L}
    return a,b,fs,sign,m


def check(d,idx,sign,m):
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    q = sign.to_numpy()[i,u]
    assert np.all(q==sign.to_numpy()[i,v])
    balance(i,u,v,list(m.items()))
    h = d.daily
    C = h["close"]
    for nm,f in [("prior5",logbp(C.shift(),C.shift(6))),("T gap",logbp(h["open"],C.shift())),
                 ("T body",logbp(C,h["open"])),("T net",logbp(C,C.shift()))]:
        x,y = (q*f.to_numpy()[i,j] for j in (u,v))
        print(nm,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    s = h["industry"].to_numpy()
    print("same sector",np.sum(s[i,u]==s[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    for label,f in [("gap",g),("post",p)]:
        loss(d,i,u,v,q,f,label)
        w = residual(f,s)
        report(d,i,u,v,q*w[i,u],q*w[i,v],"sector "+label,annual=label=="post")


def run(d):
    panel(d)
    a,b,fs,sign,m = inputs(d)
    check(d,match(a,b,fs,1,sign),sign,m)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
