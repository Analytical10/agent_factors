"""E045。日线和分钟高低核对，量化仅保留分钟末价所遗漏的范围与触价。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid,cents
from .e006_01 import prices


def days(d):
    op,hi,lo,_,close = [f.to_numpy(float) for f in prices(d)]
    ok = np.isfinite(op+hi+lo+close)&(hi>=np.maximum(op,close))&(lo<=np.minimum(op,close))
    return op,hi,lo,close,ok


def active(m):
    (o,vo),(c,vc),(h,vh),(l,vl) = [cents(m[z]) for z in ("open","close","high","low")]
    v,a = m["volume"],m["amount"]
    pos = np.isfinite(v+a)&(v>0)&(a>0)&(v==np.rint(v))
    zero = (v==0)&(a==0)
    good = pos&vo&vc&vh&vl&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    full = (good|zero).all(axis=0)&good.any(axis=0)
    return full,good,o,c,h,l


def extremes(pos,o,c,h,l):
    def hi(p):
        return np.where(pos,p,-np.inf).max(axis=0)
    def lo(p):
        return np.where(pos,p,np.inf).min(axis=0)
    nh,nl,ch,cl = hi(h),lo(l),hi(c),lo(c)
    oh,ol = np.maximum(ch,hi(o)),np.minimum(cl,lo(o))
    j = np.arange(len(ch))
    op = o[pos.argmax(axis=0),j]
    last = c[len(pos)-1-pos[::-1].argmax(axis=0),j]
    return op,nh,nl,last,ch,cl,oh,ol


def width(x,y):
    return 10000*np.log(x/y)


def inspect(k,ids,m,f,out,tally):
    op,h,l,c,ok = (z[k,ids] for z in f)
    full,pos,o,cl,hi,lo = active(m)
    mo,mh,ml,mc,ch,cc,oh,ol = extremes(pos,o,cl,hi,lo)
    b = ok&full
    same = b&(mo==op)&(mc==c)&(h==mh)&(l==ml)
    tally += [len(ids),ok.sum(),full.sum(),b.sum(),(b&(mo!=op)).sum(),(b&(mc!=c)).sum(),
              (b&(h!=mh)).sum(),(b&(l!=ml)).sum(),same.sum(),(same&(h==l)).sum(),
              (same&~pos[0]).sum(),(same&~pos[-1]).sum()]
    def pair(tag,mask,x,y=None):
        out.add(tag,k,ids[mask],x[mask],y[mask] if y is not None else None)
    def pct(tag,mask,x,y=None):
        pair(tag,mask,100.*x,100.*y if y is not None else None)
    pct("full",np.ones(len(ids),bool),full,ok)
    pct("eqOC",b,op==mo,c==mc)
    pct("eqHL",b,h==mh,l==ml)
    pct("eqAll",b,same)
    pct("clHL",b,h==ch,l==cc)
    pct("outside",b,ch>h,cc<l)
    if not same.any():
        return
    H,L,O,P,Q,R,U = [np.where(same,z,1.) for z in (h,l,op,ch,cc,oh,ol)]
    W = width(H,L)
    w = width(P,Q)
    wo = width(R,U)
    assert np.all(W>=wo-1e-8) and np.all(wo>=w-1e-8)
    pct("hi",same,P==H,R==H)
    pct("lo",same,Q==L,U==L)
    pct("both",same,(P==H)&(Q==L),(R==H)&(U==L))
    pct("neither",same,(P<H)&(Q>L),(R<H)&(U>L))
    pct("missOne",same,H-P==1,Q-L==1)
    pct("missMore",same,H-P>=2,Q-L>=2)
    pair("ticks",same,H-P,Q-L)
    pair("bp",same,width(H,P),width(Q,L))
    pair("width",same,W,w)
    pair("extra",same,wo,w)
    pct("hit",same,H*100>=101*O,L*100<=99*O)
    def passage(side,z,cap,close,ends):
        # z 标记是否到达，cap 为触及目标后多走的档数。
        for label,flag in (("",z),("edge",z&(cap==0)),("beyond",z&(cap>=1))):
            pct(side+label,same&flag,close,ends)
    a = (101*O+99)//100
    b0 = (99*O)//100
    passage("upper",H>=a,H-a,P>=a,R>=a)
    passage("lower",L<=b0,b0-L,Q<=b0,U<=b0)
    for name,mask in (("low",O<1000),("mid",(O>=1000)&(O<3000)),("high",O>=3000),
                      ("small",W<200),("wide",W>=200),
                      ("allLive",pos[1:238].all(axis=0)),("zeros",~pos[1:238].all(axis=0))):
        sel = same&mask
        pair("w"+name,sel,W,w)
        pct("h"+name,sel,P==H,Q==L)
        pct("b"+name,sel,(P==H)&(Q==L),(R==H)&(U==L))
        pct("u"+name,sel&(H>=a),P>=a,R>=a)
        pct("l"+name,sel&(L<=b0),Q<=b0,U<=b0)


def run(d):
    panel(d)
    f = days(d)
    dates = range(0,len(d.eligible),3)
    out = Book(d)
    tally = np.zeros(12,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        inspect(k,ids,m,f,out,tally)
        if seq%100==0:
            print("read",seq,len(dates),tally[:4].tolist(),tally[8:].tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally pool,day,minute,both",tally[:4].tolist())
    print("mismatch O,C,H,L",tally[4:8].tolist())
    print("tally match,flat,no925,no1459",tally[8:].tolist())
    out.show(annual=tuple(out.records),detail=tuple(out.records))


if __name__=="__main__":
    run(load(raw=True))
