"""E049 深入 1。相邻联合变动分成交间隙和分钟内移动，保留共同换序基准。"""
from collections import defaultdict
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e014_01 import triples
from .e044_01 import START,clean
from .e049_01 import moments,measure,show


def components(cx,bx,cy,by):
    gx,gy = cx-bx,cy-by
    both = moments(bx,by)
    gaps = moments(gx,gy)
    bg,gb = moments(bx,gy),moments(gx,by)
    base = .1*(bg["off"]+gb["off"])
    sudden = bg["first"]+gb["last"]
    apart = gb["first"]+bg["last"]
    return {"inside":both["extra"],"gaps":gaps["extra"],"near":sudden-base,"away":apart-base,
            "only":both["adj"],"line":both["base"],"ggadj":gaps["adj"],"ggref":gaps["base"],
            "rawNear":sudden,"rawAway":apart,"crossref":base,"midAll":both["all"],
            "midSame":both["same"],"midOff":both["off"]}


def spread(out,k,stock,c,b,which):
    xa,xb,xz = c
    ba,bb,bz = b
    p,q = components(xa,ba,xb,bb),components(xa,ba,xz,bz)
    for y,j in ((xb,p),(xz,q)):
        total = moments(xa,y)["extra"]
        assert np.allclose(total,sum(j[z] for z in ("inside","gaps","near","away")),atol=1e-7)
    for z in p:
        out.add(z,k,stock,p[z],q[z])
    for prefix,mask in which:
        for z in ("inside","gaps","near","away"):
            out.add(prefix+z,k,stock[mask],p[z][mask],q[z][mask])


def run(d):
    panel(d)
    dates = range(3,len(d.eligible),4)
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
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        aa,bb,cc = triples(d,k)
        a,b,c = np.searchsorted(ids,[aa,bb,cc])
        assert np.array_equal(ids[[a,b,c]],np.array([aa,bb,cc]))
        assert (a!=b).all() and (a!=c).all() and (b!=c).all() and len(np.unique(a))==len(a)
        op,p,ok = clean(m)
        n = m["count"]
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
        inside = [10000*np.log(p[t[:,1:],j]/op[t[:,1:],j]) for j in cols]
        spread(out,k,stock,(x,y,z),inside,cuts)
        if seq%80==0:
            print("read",seq,len(dates),counts.tolist(),flush=True)
    print("days",len(dates),missing)
    print("totals",counts.tolist())
    print("unique",*[len(s) for s in unique])
    show(out,summary)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
