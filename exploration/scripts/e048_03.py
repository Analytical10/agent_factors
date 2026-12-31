"""E048 深入 2。仅检查往返两日的量价共现，不观察将来。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .event_paths import logbp,report
from .e046_01 import count


def background(shares,sector,valid,grouped):
    out = np.full_like(shares,np.nan)
    for k in range(len(shares)):
        if grouped:
            code,lev = pd.factorize(sector[k])
            size = len(lev)
        else:
            code = np.zeros(len(sector[k]),int)
            size = 1
        use = valid[k]&(code>=0)
        g = code[use]
        raw = shares[k,use]
        num = np.bincount(g,minlength=size)[g]-1
        oth = np.bincount(g,weights=raw,minlength=size)[g]-raw
        out[k,use] = np.where(num>=(10 if grouped else 150),oth/np.maximum(num,1),np.nan)
    return out


def series(d):
    h = d.daily
    cl,op,raw,v,a = (h[x].astype(float) for x in ("close","open","raw_close","volume","amount"))
    r = logbp(cl,cl.shift())
    g = logbp(op,cl.shift())
    amp = logbp(h["high"],h["low"])
    adj = logbp(cl/raw,(cl/raw).shift()).abs()
    stable = (adj<=.1)&(adj.shift()<=.1)
    both = (v>0)&(v.shift()>0)&(a>0)&(a.shift()>0)
    leg = (r.abs()>=100)&(r.abs()<=500)
    eligible = stable&both
    ok = eligible&leg&(r.shift().abs()>=100)&(r.shift().abs()<=500)&(r*r.shift()<0)
    back = (ok&((r+r.shift()).abs()<=60)).to_numpy()
    vol = (100*v/(v+v.shift())).to_numpy()
    cash = (100*a/(a+a.shift())).to_numpy()
    print("all candidates",count(back))
    kept = back.copy()
    for k in range(1,len(kept)):
        kept[k] &= ~kept[k-1]
    assert not (kept[1:]&kept[:-1]).any()
    print("disjoint",count(kept))
    sector = h["industry"].to_numpy()
    market,ind = (background(vol,sector,eligible.to_numpy(),z) for z in (False,True))
    side = np.sign(r.to_numpy())
    near = (amp-amp.shift()).abs().to_numpy()<=50
    gaps = (g+g.shift()).abs().to_numpy()<=50
    def aligned(x):
        return np.where(side>0,x,100-x)
    up = aligned(vol)
    pay = aligned(cash)
    m,b = aligned(market),aligned(ind)
    uvol = np.where(side>0,v.to_numpy(),v.shift().to_numpy())
    dvol = np.where(side<0,v.to_numpy(),v.shift().to_numpy())
    top = np.where(side>0,amp.to_numpy(),amp.shift().to_numpy())
    low = np.where(side<0,amp.to_numpy(),amp.shift().to_numpy())
    def show(name,mask,verbose=False):
        t,x = np.where(mask)
        print("events",name,count(mask))
        def compare(label,z,y,detail=False):
            report(d,t,x,x,z[t,x],y[t,x],name+label,annual=True,detail=detail)
        compare("share",up,100-up,True)
        compare("major",100.*(uvol>dvol),100.*(dvol>uvol))
        compare("sector",up,b,True)
        compare("width",top,low)
        if verbose:
            compare("market",up,m,True)
            compare("cash",pay,100-pay)
            compare("extreme",100.*(uvol*2>=dvol*3),100.*(dvol*2>=uvol*3))
    for name,mask,rich in (("all",kept,True),("later",kept&(side>0),False),
                           ("first",kept&(side<0),False),("near",kept&near,True),
                           ("out",kept&~near,False),("tight",kept&near&gaps,True),
                           ("tightL",kept&near&gaps&(side>0),False),
                           ("tightF",kept&near&gaps&(side<0),False)):
        if mask.any():
            show(name,mask,rich)
    fs = {"rT":r.abs().to_numpy(),"rB":r.shift().abs().to_numpy(),"aT":amp.to_numpy(),
          "aB":amp.shift().to_numpy(),"gT":g.abs().to_numpy(),"gB":g.shift().abs().to_numpy()}
    z = h["float_mv"].astype(float).shift(2)
    fs["size"] = np.log(z.where(z>0)).to_numpy()
    w = [50,50,75,75,50,50,1.6]
    ready = kept&np.isfinite(sum(fs.values()))
    idx = match(ready&(side>0),ready&(side<0),list(zip(fs.values(),w)),1)
    t,u,v = idx
    print("opposite order",count(ready&(side>0)),count(ready&(side<0)),len(t))
    if not len(t):
        return
    assert (side[t,u]==1).all() and (side[t,v]==-1).all()
    for nm,z in [("vol",vol),("amount",cash),("peer",ind),("diff",vol-ind),*fs.items()]:
        report(d,t,u,v,z[t,u],z[t,v],"pair"+nm,annual=True,detail=nm in ("vol","amount","diff"))


def run(d):
    panel(d)
    series(d)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
