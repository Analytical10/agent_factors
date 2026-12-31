"""E060。比较股日内波动份额和四种刻钟参照，不跨午休累加价格变化。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid,valid_count
from .e045_01 import active


def bins(x):
    assert len(x)==240
    return x.reshape(16,15,-1).sum(axis=1)


def norm(x):
    total = x.sum(axis=0)
    assert (total>0).all()
    w = 100.*x/total
    assert np.allclose(w.sum(axis=0),100)
    return w


def distance(x,y):
    return .5*np.abs(x-y).sum(axis=0)


def curves(m):
    _,pos,o,c,h,l = active(m)
    v,a,n = (m[k] for k in ("volume","amount","count"))
    live,zero = valid_count(v,a,n)
    full = ((live&pos)|zero)[1:].all(axis=0)
    def rate(x,y):
        return (10000.*np.log(np.where(pos,x,1.)/np.where(pos,y,1.)))**2
    def sums(z):
        return bins(np.where(live,z,0.)[1:])
    raw = {"R":sums(rate(h,l)),"B":sums(rate(c,o)),"N":sums(n),"V":sums(v),
           "A":sums(live.astype(float))}
    use = full&(raw["R"].sum(axis=0)>0)&(raw["B"].sum(axis=0)>0)
    tally = [len(full),full.sum(),(full&(raw["R"].sum(axis=0)>0)).sum(),use.sum(),
             int(zero[1:,use].sum()),int(live[1:,use].sum())]
    out = {k:norm(x[:,use]) for k,x in raw.items()}
    out["T"] = np.full_like(out["N"],100./16)
    return use,out,np.all(live[1:238,use],axis=0),np.array(tally,np.int64)


def compare(out,k,u,s,live,price):
    for key,x in s.items():
        if key=="T":
            continue
        for t in range(16):
            out.add(key+str(t),k,u,x[t])
    for target in ("R","B"):
        y = s[target]
        tv = {t:distance(s[t],y) for t in "TNVA"}
        for cat,mask in (("",np.ones(len(u),bool)),("L",price<10),("H",price>=10),("F",live),("Z",~live)):
            for a,b in (("T","N"),("A","N"),("V","N"),("T","V")):
                out.add(target+cat+a+b,k,u[mask],tv[a][mask],tv[b][mask])
        for t in (0,7,8,15):
            for w in "NV":
                out.add(target+str(t)+w,k,u,y[t],s[w][t])
        for w in "NV":
            out.add(target+"AM"+w,k,u,y[:8].sum(axis=0),s[w][:8].sum(axis=0))
            out.add(target+"top"+w,k,u,y.max(axis=0),s[w].max(axis=0))


def run(d):
    panel(d)
    out = Book(d)
    tally = np.zeros(6,np.int64)
    missing = []
    dates = range(0,len(d.eligible),3)
    raw = d.daily["raw_close"].to_numpy(float)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        use,cur,live,stats = curves(m)
        tally += stats
        u = ids[use]
        if len(u):
            assert np.isfinite(raw[k,u]).all() and (raw[k,u]>0).all()
            compare(out,k,u,cur,live,raw[k,u])
        if seq%100==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",tally.tolist())
    detail = [key for key in out.records if key[-1] in ("N","V")]
    out.show(annual=tuple(detail),detail=tuple(detail))


if __name__=="__main__":
    run(load(raw=True))
