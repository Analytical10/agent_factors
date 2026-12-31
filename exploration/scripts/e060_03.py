"""E060 深入 2。按同一股日对缩放变化幅度，再对齐活动曲线的平均形状。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book
from .e060_01 import distance
from .e060_02 import sample


def align(x,y):
    center = [(x[w]+y[w])/2 for w in "VN"]
    delta = [(x[w]-y[w])/2 for w in "VN"]
    swing = [np.abs(t).sum(axis=0) for t in delta]
    target = np.minimum(*swing)
    both = [t*np.divide(target,w,out=np.zeros_like(w),where=w>0) for t,w in zip(delta,swing)]
    mid = (center[0]+center[1])/2
    size = np.maximum(abs(both[0]),abs(both[1]))
    scale = np.divide(mid,size,out=np.ones_like(mid),where=size>0).min(axis=0)
    scale = np.minimum(1.,scale)
    assert np.all(scale>=.5-1e-10)
    def adjust(cc,dd):
        pairs = [(a+b,a-b) for a,b in zip(cc,dd)]
        for j,(r,s) in enumerate(pairs):
            assert (r>=-1e-9).all() and (s>=-1e-9).all()
            assert np.allclose(r.sum(axis=0),100) and np.allclose(s.sum(axis=0),100)
            assert ((r-s)*delta[j]>=-1e-9).all()
        return pairs
    equal = adjust(center,both)
    narrow = adjust(center,[a*scale for a in both])
    common = adjust([mid,mid],[a*scale for a in both])
    for a,b in (equal,narrow,common):
        assert np.allclose(distance(*a),distance(*b),atol=1e-8)
    return {"o":adjust(center,delta),"e":equal,"n":narrow,"m":common},swing,scale


def score(a,b,u,v):
    same = .5*(distance(a,u)+distance(b,v))
    swap = .5*(distance(a,v)+distance(b,u))
    # 逐档的区间交叠长度，按两对变化是否同向来取符号。
    overlap = np.maximum(0,np.minimum(np.maximum(a,b),np.maximum(u,v))-
                         np.maximum(np.minimum(a,b),np.minimum(u,v)))
    signed = .5*(overlap*np.sign((a-b)*(u-v))).sum(axis=0)
    assert np.allclose(swap-same,signed,atol=1e-8)
    assert (abs(signed)<=np.minimum(distance(a,b),distance(u,v))+1e-8).all()
    return same,swap,swap-same


def compare(out,k,u,x,y,groups):
    methods,swing,scale = align(x,y)
    out.add("swing",k,u,*swing)
    out.add("scale",k,u,100.*scale)
    out.add("shrink",k,u,100.*(scale<1-1e-9))
    out.add("zero",k,u,100.*(np.minimum(*swing)==0))
    for w in ("R","B"):
        for mode,pairs in methods.items():
            v,n = [score(x[w],y[w],*pair) for pair in pairs]
            out.add(w+mode+"same",k,u,v[0],n[0])
            out.add(w+mode+"swap",k,u,v[1],n[1])
            for tag,sel in groups:
                out.add(w+mode+tag+"gain",k,u[sel],v[2][sel],n[2][sel])


def run(d):
    panel(d)
    ts = d.eligible.index
    dates = [k for k in range(4,len(ts)-1,6) if ts[k].year==ts[k+1].year]
    raw = d.daily["raw_close"].to_numpy(float)
    out = Book(d)
    missing = []
    tally = np.zeros(11,np.int64)
    for seq,k in enumerate(dates,1):
        a,b = sample(d,k,missing),sample(d,k+1,missing)
        if a is None or b is None:
            continue
        i,x,af,ns = a
        j,y,bf,nt = b
        u,f,g = np.intersect1d(i,j,return_indices=True)
        x = {name:v[:,f] for name,v in x.items()}
        y = {name:v[:,g] for name,v in y.items()}
        high = np.minimum(raw[k,u],raw[k+1,u])>=10
        low = np.maximum(raw[k,u],raw[k+1,u])<10
        full = af[f]&bf[g]
        tally += [ns[0],nt[0],ns[3],nt[3],len(u),low.sum(),high.sum(),(~(low|high)).sum(),
                  full.sum(),len(i)-len(u),len(j)-len(u)]
        groups = [("",np.ones(len(u),bool)),("L",low),("H",high),("F",full)]
        compare(out,k+1,u,x,y,groups)
        if seq%50==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",tally.tolist())
    out.show(annual=tuple(out.records),detail=tuple(key for key in out.records if key.endswith("gain")))


if __name__=="__main__":
    run(load(raw=True))
