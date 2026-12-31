"""E048 深入 1。收紧往返价格路径，分开与中间量占比的股票比较。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report
from .missing_legs import loss
from .e046_01 import count,decompose
from .e048_01 import setup


def middle(d,q,fs,f):
    h = d.daily
    cl,raw = h["close"].astype(float),h["raw_close"].astype(float)
    adj = logbp(cl/raw,(cl/raw).shift()).abs()
    clean = ((adj<=.1)&(adj.shift()<=.1)).to_numpy()
    legs = (f["legT"]>=100)&(f["legT"]<=500)&(f["legB"]<=-100)&(f["legB"]>=-500)
    back = clean&legs&(abs(f["total"])<=60)
    ready = np.isfinite(sum(x for x,_ in fs))
    return ready&back&(f["share"]>40)&(f["share"]<60)


def observe(d,idx,q,f):
    i,u,v = idx
    print("matches",len(i))
    if not len(i):
        return
    sign = q[i,u]
    assert np.array_equal(sign,q[i,v]) and (f["share"][i,u]>f["share"][i,v]).all()
    used = np.zeros(q.shape,bool)
    used[i,u] = used[i,v] = True
    assert used.sum()==2*len(i) and not any((used[s:]&used[:-s]).any() for s in (1,2))
    balance(i,u,v,[(k,f[k]) for k in ("legT","legB","total","hist","volume","size","price","ampT","ampB")])
    for key,z in f.items():
        report(d,i,u,v,z[i,u],z[i,v],key,annual=key in ("share","ampB","ampT","total","old"),detail=False)
    g,p = segments(d)
    groups = tuple((k,mask) for k,mask in (("up",sign>0),("down",sign<0)) if mask.any())
    ok = paths(d,i,u,v,sign,parts=(g,p),groups=groups)
    for key,z in (("gap",g),("post",p)):
        loss(d,i,u,v,sign,z,key)
    for key,take in (("seen",ok),("unseen",~ok&(i+1<len(g)))):
        if take.any():
            for fld in ("legT","total","ampT","share","volume"):
                z = f[fld]
                report(d,i[take],u[take],v[take],z[i[take],u[take]],z[i[take],v[take]],
                       key+" "+fld,detail=False,annual=False)
    decompose(d,idx,sign,g,p)


def run(d):
    panel(d)
    a,b,q,fs,f = setup(d)
    m = middle(d,q,fs,f)
    assert not ((a|b)&m).any()
    print("middle",count(m),count(m&(q>0)),count(m&(q<0)))
    extra = [(f[k],w) for k,w in (("total",40),("ampB",100),("ampT",100),("old",250))]
    tight = fs+extra
    for key,left,right in (("direct",a,b),("late",a,m),("early",m,b)):
        print("compare",key,flush=True)
        idx = match(left,right,tight,2,equal=q)
        i,u,v = idx
        for z,w in tight:
            assert (abs(z[i,u]-z[i,v])<=w).all()
        observe(d,idx,q,f)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
