"""E060 深入 1。相邻交易日同一只股票，保留刻钟交换活动份额曲线。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,Book
from .e060_01 import curves,distance


def sample(d,k,missing):
    try:
        ids,m = grid(d,k,("open","high","low","count"))
    except FileNotFoundError:
        missing.append(str(d.eligible.index[k].date()))
        return None
    use,w,active,stats = curves(m)
    return ids[use],w,active,stats


def compare(out,k,u,x,y,groups):
    def tag(prefix,key,a,b=None):
        for nm,sel in groups:
            out.add(prefix+nm+key,k,u[sel],a[sel],b[sel] if b is not None else None)
    tag("A","swing",distance(x["V"],y["V"]),distance(x["N"],y["N"]))
    tag("A","peak",.5*(x["V"].max(axis=0)+y["V"].max(axis=0)),
        .5*(x["N"].max(axis=0)+y["N"].max(axis=0)))
    for p in ("R","B"):
        fix,cross,gains,angle,concord = {},{},{},{},{}
        delta = x[p]-y[p]
        eligible = (delta**2).sum(axis=0)>0
        for w in ("V","N"):
            fix[w] = .5*(distance(x[p],x[w])+distance(y[p],y[w]))
            cross[w] = .5*(distance(x[p],y[w])+distance(y[p],x[w]))
            gains[w] = cross[w]-fix[w]
            d = x[w]-y[w]
            norm = np.sqrt((delta**2).sum(axis=0)*(d**2).sum(axis=0))
            eligible &= norm>0
            angle[w] = np.divide((d*delta).sum(axis=0),norm,out=np.zeros_like(norm),where=norm>0)
            concord[w] = 100.*((delta*d)>0).mean(axis=0)
            tag(p,"gain"+w,cross[w],fix[w])
        tag(p,"same",fix["V"],fix["N"])
        tag(p,"swap",cross["V"],cross["N"])
        tag(p,"extra",gains["V"],gains["N"])
        tag(p,"agree",concord["V"],concord["N"])
        for nm,sel in groups:
            ok = eligible&sel
            out.add(p+nm+"cos",k,u[ok],angle["V"][ok],angle["N"][ok])
        for nm,a,b in (("first",x,y),("second",y,x)):
            gv,gn = [distance(a[p],b[w])-distance(a[p],a[w]) for w in ("V","N")]
            out.add(p+nm,k,u,gv,gn)


def run(d):
    panel(d)
    out = Book(d)
    ts = d.eligible.index
    dates = [k for k in range(1,len(ts)-1,6) if ts[k].year==ts[k+1].year]
    missing = []
    raw = d.daily["raw_close"].to_numpy(float)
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
    detail = [key for key in out.records if key.endswith(("same","swap","extra","cos","agree","gainV","gainN","swing"))]
    out.show(annual=tuple(out.records),detail=tuple(detail))


if __name__=="__main__":
    run(load(raw=True))
