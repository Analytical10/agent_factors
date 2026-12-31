"""E057。收盘恰在日内极值或相隔一分，区分隔夜起点与次开后价格。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e045_01 import days
from .e046_01 import count,decompose
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report
from .missing_legs import loss


def features(d):
    h = d.daily
    op,hi,lo,c,valid = days(d)
    cl,raw,v = (h[k].astype(float) for k in ("close","raw_close","amount"))
    g = logbp(h["open"],cl.shift()).to_numpy()
    q = np.sign(c-op)
    extreme = np.where(q>0,hi,lo)
    ticks = q*(extreme-c)
    step = q*10000*np.log(extreme/c)
    drift = logbp(cl/raw,(cl/raw).shift()).abs().to_numpy()
    body = abs(logbp(cl,h["open"]).to_numpy())
    amp = logbp(h["high"],h["low"])
    keep = valid&(drift<=.1)&(body>=60)&(body<400)&(hi-lo>=10)
    def log(x):
        return np.log(x.where(x>0)).to_numpy()
    data = {"body":body,"gapT":g*q,"net":g*q+body,"amp":amp.to_numpy(),"ticks":ticks,"step":step,
            "price":raw.to_numpy(),"lprice":log(raw),"relative":log(v/v.shift().rolling(20).median()),
            "size":log(h["float_mv"].astype(float).shift()),"hist":log(amp.shift().rolling(20).mean()),
            "cash":log(v.shift().rolling(20).median()),
            "past":q*logbp(cl.shift(),cl.shift(6)).to_numpy(),
            "prior":q*logbp(cl.shift(),cl.shift(2)).to_numpy(),
            "round":100.*(extreme%50==0),"other":amp.to_numpy()-step-body}
    fs = [(data[k],w) for k,w in (("body",70),("gapT",75),("amp",100),("lprice",.35),("relative",.70))]
    ready = keep&np.isfinite(sum(x for x,w in fs))
    print("poolcases",count(keep),count(ready))
    for k in (0,1,2):
        m = ready&(ticks==k)
        print("candidates",k,count(keep&(ticks==k)),count(m),count(m&(q>0)),count(m&(q<0)))
    return ready,q,fs,data


def observe(d,idx,q,z):
    i,u,v = idx
    print("matched",len(i))
    if not len(i):
        return
    w = q[i,u]
    assert np.array_equal(w,q[i,v]) and (z["ticks"][i,u]==0).all() and (z["ticks"][i,v]==1).all()
    balance(i,u,v,[(key,z[key]) for key in ("body","gapT","amp","lprice","relative","size","hist","past")])
    for key,f in z.items():
        report(d,i,u,v,f[i,u],f[i,v],key,detail=False,annual=key in ("body","net","past","prior","step","other","hist"))
    g,p = segments(d)
    low = z["price"][i,u]<10
    groups = (("up",w>0),("down",w<0),("low",low),("high",~low))
    masks = tuple((tag,k) for tag,k in groups if k.any())
    common = paths(d,i,u,v,w,parts=(g,p),groups=masks)
    x,y = w*g[i,u],w*g[i,v]
    a,b = z["step"][i,u],z["step"][i,v]
    for tag,m in (("all",common),)+masks:
        mask = m&common
        if not mask.any():
            continue
        for key,f,h in (("open",x,y),("dist",a,b),("edge",x-a,y-b)):
            report(d,i[mask],u[mask],v[mask],f[mask],h[mask],key+" "+tag,
                   detail=key=="edge",annual=tag=="all")
    for nm,f in (("gap",g),("post",p)):
        loss(d,i,u,v,w,f,nm)
    for tag,m in (("seen",common),("unseen",~common&(i+1<len(g)))):
        if m.any():
            for key in ("net","price","amp","relative"):
                f = z[key]
                report(d,i[m],u[m],v[m],f[i[m],u[m]],f[i[m],v[m]],
                       tag+" "+key,annual=False,detail=False)
    decompose(d,idx,w,g,p)


def run(d):
    panel(d)
    ready,q,fs,z = features(d)
    a,b = [ready&(z["ticks"]==k) for k in (0,1)]
    observe(d,match(a,b,fs,1,equal=q),q,z)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
