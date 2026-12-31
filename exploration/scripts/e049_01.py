"""E049。同行相对异业多出的十分钟共同变化，按分钟相隔距离分解。"""
from collections import defaultdict
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid,cents,valid_count
from .e014_01 import triples
from .e044_01 import START


def moments(x,y):
    same = (x*y).sum(axis=1)
    together = x.sum(axis=1)*y.sum(axis=1)
    forward = (x[:,:-1]*y[:,1:]).sum(axis=1)
    backward = (y[:,:-1]*x[:,1:]).sum(axis=1)
    next1 = forward+backward
    off = together-same
    distant = off-next1
    # 十根共同换序时，九十个异位有向配对有十八个落在相邻位置。
    base = off*.2
    return {"same":same,"all":together,"off":off,"adj":next1,"far":distant,
            "first":forward,"last":backward,"base":base,"extra":next1-base}


def measure(out,k,stock,x,y,z,which,sector,summary):
    a,b = moments(x,y),moments(x,z)
    for name in a:
        out.add(name,k,stock,a[name],b[name])
    for prefix,take in which:
        for name in ("same","all","off","adj","extra"):
            out.add(prefix+name,k,stock[take],a[name][take],b[name][take])
    groups,idx = np.unique(sector,return_inverse=True)
    cols = [np.bincount(idx)]
    for name in ("same","all","off","adj","extra"):
        cols.append(np.bincount(idx,weights=a[name]-b[name]))
    for sec,val in zip(groups,np.stack(cols,axis=1)):
        summary[sec] += val


def show(out,sector):
    cols = np.stack(list(sector.values()))
    totals = cols.sum(axis=0)
    for j,name in enumerate(("same","all","off","adj","extra"),1):
        loo = (totals[j]-cols[:,j])/(totals[0]-cols[:,0])
        print("sector",name,int(totals[0]),len(cols),int((cols[:,j]>0).sum()),
              round(totals[j]/totals[0],5),round(loo.min(),5),round(loo.max(),5))
    out.show(annual=tuple(out.records),detail=tuple(out.records))


def run(d):
    panel(d)
    dates = range(1,len(d.eligible),4)
    out = Book(d)
    summary = defaultdict(lambda:np.zeros(6))
    counts = np.zeros(8,np.int64)
    unique = [set() for _ in range(3)]
    missing = []
    gridpos = START[:,None]+np.arange(-1,10)
    assert (gridpos//121==gridpos[:,0,None]//121).all()
    assert len(np.unique(gridpos[:,1:]))==200
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("count",))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        aa,bb,cc = triples(d,k)
        a,b,c = np.searchsorted(ids,[aa,bb,cc])
        assert np.array_equal(ids[[a,b,c]],np.array([aa,bb,cc]))
        assert (a!=b).all() and (a!=c).all() and (b!=c).all() and len(np.unique(a))==len(a)
        p,valid = cents(m["close"])
        vol = m["volume"]
        n = m["count"]
        ok = valid&valid_count(vol,m["amount"],n)[0]&(vol==np.rint(vol))
        live = ok[gridpos].all(axis=1)
        ready = live[:,a]&live[:,b]&live[:,c]
        ii,jj = np.where(ready)
        counts += [len(ids),len(aa),ready.size,live[:,a].sum(),
                   (live[:,a]&live[:,b]).sum(),(live[:,a]&live[:,c]).sum(),len(ii),len(np.unique(jj))]
        for seen,q in zip(unique,(aa,bb,cc)):
            seen.update(q[jj].tolist())
        if not len(ii):
            continue
        t = gridpos[ii]
        cols = [v[jj,None] for v in (a,b,c)]
        x,y,z = [10000*np.diff(np.log(p[t,j]),axis=1) for j in cols]
        deep = np.minimum.reduce([n[t,j].min(axis=1) for j in cols])>=20
        regular = np.maximum.reduce([abs(v).max(axis=1) for v in (x,y,z)])<=50
        price = np.minimum.reduce([p[t[:,0],j[:,0]] for j in cols])>=1000
        am = ii<10
        cuts = [("am",am),("pm",~am),("dense",deep),("thin",~deep),
                ("calm",regular),("jump",~regular),("higher",price),("lower",~price)]
        stock = aa[jj]
        industry = d.daily["industry"].iloc[k,stock].to_numpy()
        measure(out,k,stock,x,y,z,cuts,industry,summary)
        if seq%80==0:
            print("read",seq,len(dates),counts.tolist(),flush=True)
    print("days",len(dates),missing)
    print("totals",counts.tolist())
    print("unique",*[len(s) for s in unique])
    show(out,summary)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
