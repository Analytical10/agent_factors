"""E063。大实体而成交手数低于历史常态，对照同向普通量的隔夜与开盘后变化。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e046_01 import count,decompose
from .daily_pairs import match,balance
from .event_paths import logbp,report,segments,paths
from .missing_legs import loss


def measure(d):
    h = d.daily
    op,hi,lo,cl,raw,mv,cash,vol = [h[k].astype(float) for k in
        ("open","high","low","close","raw_close","float_mv","amount","volume")]
    def log(x):
        return np.log(x.where(x>0)).to_numpy()
    def median(x):
        return x.shift().rolling(20).median()
    b = logbp(cl,op)
    q = np.sign(b)
    amp = logbp(hi,lo)
    rate = 10*cash/mv.where(mv>0)
    ref = median(vol)
    prev = median(rate)
    z = dict(body=abs(b),gapT=q*logbp(op,cl.shift()),total=q*logbp(cl,cl.shift()),
             amp=amp,dist=logbp(hi,cl).where(q>0,logbp(cl,lo)),ratio=vol/ref,
             amountRatio=cash/median(cash),oldRate=prev,rate=rate,prior=q*logbp(cl.shift(),cl.shift(2)),
             past=q*logbp(cl.shift(),cl.shift(6)),past20=q*logbp(cl.shift(),cl.shift(21)),
             oldVol=vol.shift()/ref,recent=vol.shift().rolling(5).mean()/ref,
             early=vol.shift(6).rolling(15).mean()/ref,meanRatio=vol/vol.shift().rolling(20).mean())
    z = {k:f.to_numpy() for k,f in z.items()}
    z.update(hist=log(amp.shift().rolling(20).mean()),base=log(prev),size=log(mv.shift()),
             price=log(raw.shift()),cash=log(median(cash)))
    return z,q.to_numpy()


def setup(d):
    z,q = measure(d)
    limits = (("body",50),("gapT",60),("amp",90),("hist",.35),("base",.65),("size",1.0))
    fs = [(z[k],w) for k,w in limits]
    move = (z["body"]>=150)&(z["body"]<=450)
    val = z["ratio"]
    ready = np.isfinite(sum(x for x,w in fs)+val)&(val>0)
    print("move",count(move),count(move&ready))
    a,b = move&ready&(val<=.75),move&ready&(val>=.9)&(val<=1.1)
    print("ready",count(a),count(b))
    for sign in (1,-1):
        print("side",sign,count(a&(q==sign)),count(b&(q==sign)))
    return a,b,z,q,fs


def observe(d,idx,q,z):
    i,u,v = idx
    print("matched",len(i))
    if not len(i):
        return
    direction = q[i,u]
    assert (direction==q[i,v]).all()
    assert (z["ratio"][i,u]<=.75).all() and (abs(z["ratio"][i,v]-1)<=.1000001).all()
    for a in (u,v):
        assert np.allclose(*[f[i,a] for f in (z["total"],z["gapT"]+z["body"])])
    balance(i,u,v,[(k,z[k]) for k in ("body","gapT","amp","hist","base","size","price","prior","past","dist")])
    for key,x in z.items():
        report(d,i,u,v,x[i,u],x[i,v],key,detail=False,annual=key in
               ("prior","past","past20","ratio","oldVol","recent","early","rate","dist","total"))
    g,p = segments(d)
    groups = (("up",direction>0),("down",direction<0))
    ok = paths(d,i,u,v,direction,parts=(g,p),groups=tuple((t,m) for t,m in groups if m.any()))
    for label,f in (("gap",g),("post",p)):
        loss(d,i,u,v,direction,f,label)
    for title,m in (("seen",ok),("unseen",~ok&(i+1<len(g)))):
        if m.any():
            for name in ("ratio","amp","body","rate","prior","past"):
                f = z[name]
                report(d,i[m],u[m],v[m],f[i[m],u[m]],f[i[m],v[m]],title+" "+name,annual=False,detail=False)
    decompose(d,idx,direction,g,p)


def run(d):
    panel(d)
    a,b,z,q,fs = setup(d)
    observe(d,match(a,b,fs,1,equal=q),q,z)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
