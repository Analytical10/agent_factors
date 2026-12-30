"""E025 深入 2. 保留原事件和配对，补算全部同日可比参照及交集。"""
import numpy as np
from exploration.data import load
from .e025_02 import inputs
from .event_paths import logbp,segments,report
from .daily_pairs import match
from .paired import panel


def run(d):
    panel(d)
    a,b,fs,move = inputs(d)
    h = d.daily
    T0 = logbp(h["open"],h["close"].shift())
    T1 = logbp(h["close"],h["open"])
    alt = fs+[(T0,40),(T1,60)]
    i,u,v = match(a,b,alt,1)
    old = {(t,x):y for t,x,y in zip(*match(a,b,fs,1))}
    b = b.to_numpy()
    cols = [(np.asarray(f),w) for f,w in alt]
    pools = []
    for t,x,y in zip(i,u,v):
        ok = b[t].copy()
        for f,w in cols:
            ok &= abs(f[t]-f[t,x])<=w
        assert ok[y]
        pools.append(np.flatnonzero(ok))
    n = np.array([len(p) for p in pools])
    j = np.repeat(np.arange(len(i)),n)
    w = np.concatenate(pools)
    print("reference stocks,mentions,unique days x stocks",len(np.unique(w)),len(w),
          len(np.unique(i[j]*b.shape[1]+w)))
    print("n=1,n>=2,max",np.sum(n==1),np.sum(n>=2),max(n))
    vv = np.array([old.get((t,x),-1) for t,x in zip(i,u)])
    print("common T events, same controls",np.sum(vv>=0),np.sum(vv==v))
    print("c column in aggregate rows refers to original single reference")
    def ref(f,extra=False):
        val = f[i[j],w]
        ok = np.isfinite(val)
        if extra:
            ok &= w!=v[j]
        count = np.bincount(j[ok],minlength=len(i))
        return (np.bincount(j[ok],weights=val[ok],minlength=len(i))/
                np.where(count>0,count,np.nan))
    for lab,f in [("T gap",T0),("T body",T1),("prior5",fs[-1][0]),("last body",T1.shift())]:
        f = f.to_numpy()
        report(d,i,u,v,f[i,u],ref(f),lab,own=False,detail=False,annual=False)
    for lab,f in zip(["gap","post"],segments(d)):
        x = f[i,u]
        y = ref(f)
        valid = np.isfinite(f[i[j],w])
        print("valid references",valid.sum(),len(np.unique(w[valid])),
              "for pairs",len(np.unique(w[valid&np.isfinite(x[j])])))
        report(d,i,u,v,x,y,"pool "+lab)
        z = ref(f,True)
        k = n>=2
        report(d,i[k],u[k],v[k],x[k],z[k],"other "+lab,annual=False,detail=False)
        for k,desc in [(n==1,"singleton"),(n>=2,"multiple"),(vv>=0,"intersection")]:
            flags = [(y,"pool"),(f[i,v],"single")]
            if desc=="intersection":
                flags.append((f[i,np.maximum(vv,0)],"basic"))
            if desc=="multiple":
                flags.append((z,"other"))
            common = k&np.isfinite(x)
            for val,label in flags:
                common &= np.isfinite(val)
            for val,label in flags:
                if desc=="singleton" and label!="single":
                    continue
                altv = vv if label=="basic" else v
                report(d,i[common],u[common],altv[common],x[common],val[common],
                       desc+" "+label+" "+lab,annual=False,detail=False,own=False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
