"""E050 深入 1。相同的停留判断，单独控制尾段移动并核对共同端。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e045_01 import active,days
from .e046_01 import count,decompose
from .daily_pairs import match,balance
from .event_paths import segments,report
from .e050_01 import setup,observe


def bp(x,y):
    use = np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)
    ratio = np.full(np.broadcast_shapes(x.shape,y.shape),np.nan)
    return 10000*np.log(np.divide(x,y,out=ratio,where=use))


def sample(d,dates):
    op,hi,lo,cl,valid = days(d)
    keys = ("below","above","pm","am","ampPM","low","high","avg","late","final","live","ties","mid")
    z = {k:np.full(op.shape,np.nan) for k in keys}
    tally = np.zeros(7,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        full,ok,o,c,h,l = active(m)
        p = slice(121,238)
        live = ok[p].sum(axis=0)
        ready = valid[k,ids]&ok[120]&ok[-1]&(cl[k,ids]==c[-1])&(live>=105)
        noon,end = c[120],c[-1]
        x,y = np.minimum(noon,end),np.maximum(noon,end)
        below = ((c[p]<x)&ok[p]).sum(axis=0)
        above = ((c[p]>y)&ok[p]).sum(axis=0)
        ties = ((c[p]==noon)&ok[p]).sum(axis=0)
        low = np.where(ok[p],l[p],np.inf).min(axis=0)
        high = np.where(ok[p],h[p],-np.inf).max(axis=0)
        avg = np.where(ok[p],bp(c[p],noon),0.).sum(axis=0)/np.maximum(live,1)
        pm = bp(end,noon)
        am = bp(noon,op[k,ids])
        late = np.where(ok[210],bp(end,c[210]),np.nan)
        final = np.where(ok[237],bp(end,c[237]),np.nan)
        keep = ready&(abs(pm)<=30)
        tally += [len(ids),ok[120].sum(),ready.sum(),keep.sum(),(keep&(below>=78)).sum(),
                  (keep&(above>=78)).sum(),(keep&(live==117)).sum()]
        assert np.isfinite(bp(high,low)[keep]).all()
        for name,a in zip(keys,(below,above,pm,am,bp(high,low),bp(low,noon),bp(high,noon),
                                avg,late,final,live,ties,noon/100)):
            z[name][k,ids[keep]] = a[keep]
        if seq%100==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("counts",tally.tolist())
    return z


def changes(d,base,tight,z):
    def maps(idx,left):
        i,u,v = idx
        return dict(zip(zip(i,u if left else v),v if left else u))
    gap,post = segments(d)
    for side,left in (("heldLow",True),("heldHigh",False)):
        p,q = maps(base,left),maps(tight,left)
        keys = sorted(set(p)&set(q))
        if not keys:
            print("held",side,0)
            continue
        i,k = np.array(keys,int).T
        u = np.array([p[t] for t in keys])
        v = np.array([q[t] for t in keys])
        print("held",side,len(i),int((u==v).sum()),len(np.unique(k)),len(np.unique(i)))
        for name,f in [("gap",gap),("post",post),
              ("late",z["late"]),("last",z["final"]),("position",z["avg"])]:
            ok = np.isfinite(f[i,k]+f[i,u]+f[i,v])
            if not ok.any():
                continue
            t,a,b,c = i[ok],k[ok],u[ok],v[ok]
            x,y,h = f[t,a],f[t,b],f[t,c]
            old,new = ((x-y,x-h) if left else (y-x,h-x))
            report(d,t,a,c,new,old,side+name,detail=name in ("gap","post"),annual=name in ("gap","post"))


def run(d):
    panel(d)
    z = sample(d,range(1,len(d.eligible),2))
    a,b,q,fs = setup(d,z)
    extra = [(z["late"],20),(z["final"],10)]
    ready = np.isfinite(z["late"]+z["final"])
    print("tail ready",count(a&ready),count(b&ready))
    base = match(a,b,fs,1,equal=q)
    tight = match(a&ready,b&ready,fs+extra,1,equal=q)
    for name,idx in (("base",base),("tight",tight)):
        print("compare",name)
        observe(d,idx,z,q)
    print("compare held")
    changes(d,base,tight,z)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
