"""E030. 流通市值占比上移，剔除总股数代理及价格换算同时变化的情形。"""
import numpy as np
from exploration.data import load
from .event_paths import logbp,report,paths,segments
from .paired import panel,shape
from .daily_pairs import match,balance
from .e020_02 import residual


def inputs(d):
    h = d.daily
    C,raw,F,V = [h[z].astype(float) for z in ("close","raw_close","float_mv","total_mv")]
    frac = (100*F/V).where((V>0)&(F>0)&(F<=1.0005*V))
    delta = frac-frac.shift()
    shares = V/raw.where(raw>0)
    change = logbp(shares,shares.shift())
    factor = C/raw.where(raw>0)
    unit = logbp(factor,factor.shift())
    R = logbp(h["high"],h["low"])
    A = R.shift().rolling(20).mean()
    past = logbp(C.shift(),C.shift(6))
    amt = h["amount"].astype(float)
    normal = amt.shift().rolling(20).median()
    L = np.log(amt/normal)
    Y = np.log(d.after("amount",1).astype(float)/normal)
    prev = np.log(amt.shift().rolling(5).mean()/amt.shift(6).rolling(15).mean())
    ready = (A>0)&np.isfinite(delta+change+unit+L+past+prev)
    fixed = ready&(change.abs()<=10)&(unit.abs()<=1)
    a,b = fixed&(delta>=2),fixed&(delta.abs()<=.01)
    print("ready,all 2pp+,stable totals,up,flat",shape(ready),shape(ready&(delta>=2)),
          shape(fixed),shape(a),shape(b))
    price = np.log(raw.where(raw>0)).shift()
    size = np.log(V.where(V>0)).shift()
    fs = [(frac.shift(),10),(size,.8),(price,.7),
          (np.log(A.where(A>0)),.3),(past,300)]
    extra = {"delta":delta,"shares":change,"unit":unit,"pre amount":prev,
             "T gap":logbp(h["open"],C.shift()),"T body":logbp(C,h["open"]),
             "T amount":L,"T+1 amount":Y}
    return a,b,fs,extra


def check(d,idx,fs,extra):
    i,u,v = idx
    if len(i)==0:
        print("empty")
        return
    h = d.daily
    balance(i,u,v,list(zip(["old float %","ln total","ln price","ln normal","prev5"],
        [z[0] for z in fs[:5]]))+list(extra.items())[:4])
    for label in ("T gap","T body","T amount","T+1 amount"):
        x,y = [extra[label].to_numpy()[i,j] for j in (u,v)]
        report(d,i,u,v,x,y,label,annual=True,detail=True)
    sec = h["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,1,parts=(g,p))
    for name,f in [("gap",g),("post",p)]:
        r = residual(f,sec)
        report(d,i,u,v,r[i,u],r[i,v],"sector "+name,annual=name=="post")


def run(d):
    panel(d)
    a,b,fs,extra = inputs(d)
    check(d,match(a,b,fs,1),fs,extra)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv","total_mv"),industry=True))
