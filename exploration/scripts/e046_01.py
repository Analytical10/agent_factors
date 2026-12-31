"""E046。开收在前日范围之外，全天未回到前日边界与曾经触及的次日路径。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e045_01 import days
from .e036_05 import outside
from .daily_pairs import match,balance
from .event_paths import report,paths,segments,logbp,fmt
from .missing_legs import loss


def count(mask):
    return [int(mask.sum()),int(mask.any(axis=0).sum()),int(mask.any(axis=1).sum())]


def lag(z):
    a = np.empty_like(z,dtype=float)
    a[0] = np.nan
    a[1:] = z[:-1]
    return a


def setup(d):
    h = d.daily
    op,hi,lo,cl,valid = days(d)
    adj = h["close"].astype(float)
    raw = h["raw_close"].astype(float)
    scale = adj/raw
    change = logbp(scale,scale.shift()).to_numpy()
    gap = logbp(h["open"],adj.shift()).to_numpy()
    ok = valid&np.isfinite(change)&(lag(valid)==1)&(abs(change)<=.1)
    size = (abs(gap)>=50)&(abs(gap)<=400)
    q = np.sign(gap)
    line = np.where(q>0,lag(hi),lag(lo))
    near = np.where(q>0,lo,hi)
    start = (op-line)*q
    finish = (cl-line)*q
    dist = (near-line)*q
    jumped = ok&size&(start>=2)
    possible = jumped&(finish>=1)
    miss = possible&(dist>=1)
    touch = possible&(dist<=0)
    print("counts stable,gap,beyond,close outside",count(ok),count(ok&size),
          count(jumped),count(possible))
    print("before hist event,control",count(miss),count(touch))
    def log(x):
        return np.log(x.astype(float).where(x>0)).to_numpy()
    amp = logbp(h["high"],h["low"])
    amount = h["amount"].astype(float)
    ref = amount.shift().rolling(20).median()
    money = log(amount/ref.where(ref>0))
    day = logbp(adj,h["open"]).to_numpy()
    past = logbp(adj.shift(),adj.shift(6)).to_numpy()
    old = logbp(adj.shift(),adj.shift(2)).to_numpy()
    f = {"gapT":q*gap,"clear":q*10000*np.log(op/line),"dayT":q*day,
         "hist":log(amp.shift().rolling(20).mean()),"size":log(h["float_mv"].shift()),
         "cash":log(ref),"price":log(raw.shift()),"relative":money,
         "amp":amp.to_numpy(),"prior":q*old,"past":q*past,"oldAmp":amp.shift().to_numpy(),
         "finish":q*10000*np.log(cl/line),"dist":q*10000*np.log(near/line),
         "ticks":dist,"exact":100.*(dist==0),"total":q*(gap+day)}
    fs = [(f[z],v) for z,v in (("gapT",60),("clear",40),("dayT",100),("hist",.35))]
    ready = np.isfinite(sum(x for x,_ in fs))
    a,b = miss&ready,touch&ready
    print("ready event,control",count(a),count(b))
    for j in (1,-1):
        print("direction",j,count(a&(q==j)),count(b&(q==j)))
    return a,b,q,fs,f


def decompose(d,idx,sign,g,p,split=True):
    i,u,v = idx
    involved = np.zeros(g.shape,bool)
    involved[i,u] = involved[i,v] = True
    sec = d.daily["industry"].to_numpy()
    print("pair sectors",np.sum(sec[i,u]==sec[i,v]),np.sum(pd.isna(sec[i,u])|pd.isna(sec[i,v])))
    z1,z2 = [outside(z,sec,involved) for z in (g,p)]
    common = np.isfinite(z1[i,u]+z1[i,v]+z2[i,u]+z2[i,v])
    print("sector common",common.sum())
    for label,z,n in (("gap",g,z1),("post",p,z2)):
        x,y,s,t = (sign*f[i,j] for f,j in ((z,u),(z,v),(n,u),(n,v)))
        report(d,i,u,v,s,t,"net "+label)
        if not common.any():
            continue
        for name,a,b in (("raw",x,y),("peer",x-s,y-t),("clean",s,t)):
            report(d,i[common],u[common],v[common],a[common],b[common],name+" "+label,
                   annual=True,detail=(label=="post"))
        if split:
            for side,m in (("up",sign>0),("down",sign<0)):
                m = m&common
                if m.any():
                    report(d,i[m],u[m],v[m],s[m],t[m],"clean "+label+" "+side,detail=False,annual=label=="post")
    return common


def observe(d,idx,q,f):
    i,u,v = idx
    print("matches",len(i))
    if not len(i):
        return
    sign = q[i,u]
    assert np.array_equal(sign,q[i,v]) and (f["ticks"][i,u]>=1).all() and (f["ticks"][i,v]<=0).all()
    assert len(np.unique(np.r_[u,v]+np.tile(i,2)*len(q[0])))==2*len(i)
    balance(i,u,v,[(a,f[a]) for a in ("gapT","clear","dayT","hist","price","size","relative","amp")])
    for key,z in f.items():
        report(d,i,u,v,z[i,u],z[i,v],key,annual=key in ("past","dayT","total","amp"),detail=False)
    tags = (("up",sign>0),("down",sign<0),("exact",f["ticks"][i,v]==0),("beyond",f["ticks"][i,v]<0))
    g,p = segments(d)
    common = paths(d,i,u,v,sign,parts=(g,p),groups=tuple((a,b) for a,b in tags if b.any()))
    for tag,z in (("gap",g),("post",p)):
        loss(d,i,u,v,sign,z,tag)
    for tag,mask in (("seen",common),("unseen",~common&(i+1<len(g)))):
        if mask.any():
            for key in ("total","amp","relative","dist"):
                z = f[key]
                report(d,i[mask],u[mask],v[mask],z[i[mask],u[mask]],z[i[mask],v[mask]],
                       tag+" "+key,annual=False,detail=False)
    decompose(d,idx,sign,g,p)


def run(d):
    panel(d)
    a,b,q,fs,f = setup(d)
    idx = match(a,b,fs,1,equal=q)
    observe(d,idx,q,f)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
