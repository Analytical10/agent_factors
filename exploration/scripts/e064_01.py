"""E064。刻钟内连续同向的频率，按涨跌平次数精算置换期望。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e044_01 import clean


def blocks(m):
    op,c,ok = clean(m)
    def make(z):
        return z[1:226].reshape(15,15,-1)
    inside = make(ok).all(axis=1)
    t,j = np.where(inside)
    ends = make(c)[t,:,j]
    starts = make(op)[t,:,j]
    raw = np.sign(np.diff(ends,axis=1)).astype(np.int8)
    body = np.sign(ends[:,1:]-starts[:,1:]).astype(np.int8)
    assert raw.shape==body.shape==(len(t),14)
    return t,j,ends[:,0],raw,body


def falls(n,w):
    a = np.ones_like(n,dtype=np.int64)
    for z in range(w):
        a = a*np.maximum(n-z,0)
    return a


def allsame(m,w):
    a = m[:,:15-w].copy()
    for j in range(1,w):
        a &= m[:,j:j+15-w]
    return a.sum(axis=1)


def moments(s,w):
    up,down = (s>0).sum(axis=1),(s<0).sum(axis=1)
    free = falls(up+down,w)
    active = allsame(s!=0,w)
    x,y = allsame(s>0,w),allsame(s<0,w)
    assert np.all(x+y<=active)
    one,two = falls(up,w),falls(down,w)
    scale = 100./(15-w)
    a = 100.*(one+two)/falls(14,w)
    px,py = (scale*active*z/np.maximum(free,1) for z in (one,two))
    assert np.all((free>0)|(active==0))
    return (scale*(x+y),a,px+py,scale*x,px,scale*y,py,scale*active)


def record(out,k,ids,m,audit):
    t,j,price,raw,body = blocks(m)
    u = ids[j]
    audit += [len(ids),15*len(ids),len(t),len(np.unique(j)),(raw==0).sum(),
              (body==0).sum(),((raw!=0)&(body!=0)).sum(),(raw!=body).sum()]
    if not len(u):
        return
    masks = {"AM":t<8,"PM":t>=8,"First":t==0,"Low":price<1000,"High":price>=1000}
    for method,s in (("C",raw),("B",body)):
        out.add(method+"flat",k,u,100.*(s==0).mean(axis=1))
        for w in (2,3,4):
            x,allp,fixp,a,p,b,r,nonzero = moments(s,w)
            name = method+str(w)
            out.add(name+"all",k,u,x,allp)
            out.add(name+"fix",k,u,x,fixp)
            out.add(name+"up",k,u,a,p)
            out.add(name+"down",k,u,b,r)
            out.add(name+"chance",k,u,nonzero)
            for label,keep in masks.items():
                out.add(name+label,k,u[keep],x[keep],fixp[keep])


def run(d):
    panel(d)
    out = Book(d)
    audit = np.zeros(8,np.int64)
    missing = []
    dates = range(0,len(d.eligible),3)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        record(out,k,ids,m,audit)
        if seq%100==0:
            print("read",seq,len(dates),audit.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",audit.tolist())
    detail = tuple(z for z in out.records if not z.endswith("chance"))
    out.show(annual=detail,detail=detail)


if __name__=="__main__":
    run(load(raw=True))
