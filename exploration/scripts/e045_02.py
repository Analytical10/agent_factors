"""E045 深入 1。全天曾经看见价格线时，首次触及时间及双侧次序的偏差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e045_01 import days,active,extremes


MISSING = 241


def first(x):
    return np.where(x.any(axis=0),x.argmax(axis=0),MISSING)


def part(t):
    return np.where(t==0,0,np.where(t<=120,1,np.where(t<MISSING,2,3)))


def inspect(k,ids,m,f,out,tally):
    op,h,l,c,ok = (z[k,ids] for z in f)
    full,pos,o,cl,hi,lo = active(m)
    mo,mh,ml,mc,ch,cc,oh,ol = extremes(pos,o,cl,hi,lo)
    b = ok&full
    same = b&(mo==op)&(mc==c)&(h==mh)&(l==ml)
    tally[:6] += [len(ids),b.sum(),same.sum(),(b&(mo!=op)).sum(),(b&(mc!=c)).sum(),
                  (b&((mh!=h)|(ml!=l))).sum()]
    up = (101*op+99)//100
    down = 99*op//100
    def add(key,mask,x,y):
        out.add(key,k,ids[mask],100.*x[mask],100.*y[mask])
    def cross(tag,line,src,end,oc,positive):
        def hit(z):
            return first(pos&((z>=line) if positive else (z<=line)))
        a,e,p = (hit(x) for x in (src,end,oc))
        event = same&(a<MISSING)
        assert np.array_equal(event,same&((h>=line) if positive else (l<=line)))
        assert (a[event]<=p[event]).all() and (p[event]<=e[event]).all()
        a0 = np.minimum(a,MISSING-1)
        head = src[a0,np.arange(len(a))]
        stamp = part(a)
        def cls(x):
            return (x==a,(x>a)&(x<=a+5)&(stamp==part(x)),
                    (x>a+5)&(stamp==part(x)),(x<MISSING)&(part(x)>stamp),x==MISSING)
        ec,pc = cls(e),cls(p)
        for name,x,y in zip(("now","next","slow","later","miss"),ec,pc):
            add(tag+name,event,x,y)
        for side in (ec,pc):
            assert (np.sum(side,axis=0)[event]==1).all()
        add(tag+"any",event,e<MISSING,p<MISSING)
        add(tag+"err",event,e>a,p>a)
        add(tag+"late",event,(e>a)&(e<MISSING),(p>a)&(p<MISSING))
        add(tag+"both",event&(e<MISSING),e==a,p==a)
        for key,mask in (("edge",head==line),("beyond",head!=line),
                         ("start",a<=10),("am",(a>10)&(a<=120)),("pm",a>120),
                         ("low",op<1000),("mid",(op>=1000)&(op<3000)),("high",op>=3000)):
            add(tag+key,event&mask,e==a,p==a)
        return a,e,p
    a,x,r = cross("u",up,hi,cl,np.maximum(o,cl),True)
    z,y,s = cross("l",down,lo,cl,np.minimum(o,cl),False)
    two = same&(a<MISSING)&(z<MISSING)
    ordered = two&(a!=z)
    tally[6:]+= [two.sum(),(two&(a==z)).sum(),(ordered&(a<z)).sum(),(ordered&(z<a)).sum(),
                 (ordered&(x==a)&(y==z)).sum(),(ordered&(r==a)&(s==z)).sum()]
    def order(p,q):
        both = (p<MISSING)&(q<MISSING)
        side = np.sign(p-q)*np.sign(a-z)
        return (both,both&(side>0),both&(side<0),both&(side==0),
                (p<MISSING)^(q<MISSING),(p==MISSING)&(q==MISSING),side<0)
    one,more = order(x,y),order(r,s)
    for word,g,j in zip(("seen","right","wrong","tie","single","none","falsefirst"),one,more):
        add(word,ordered,g,j)
    for h1 in (one,more):
        assert (sum(t.astype(int) for t in h1[1:6])[ordered]==1).all()
    add("timed",ordered,(x==a)&(y==z),(r==a)&(s==z))
    add("infer",ordered&one[0],one[2],more[2])
    add("oneTie",ordered&one[0],one[3],more[3])
    for tag,mask in (("up",a<z),("down",a>z),("samepart",part(a)==part(z)),("different",part(a)!=part(z))):
        add(tag+"seen",ordered&mask,one[0],more[0])
        add(tag+"wrong",ordered&mask,one[2],more[2])
        add(tag+"time",ordered&mask,(x==a)&(y==z),(r==a)&(s==z))


def run(d):
    panel(d)
    f = days(d)
    dates = range(1,len(d.eligible),3)
    out = Book(d)
    missing = []
    tally = np.zeros(12,np.int64)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        inspect(k,ids,m,f,out,tally)
        if seq%100==0:
            print("read",seq,len(dates),tally[:3].tolist(),tally[6:8].tolist(),flush=True)
    print("days",len(dates),missing)
    print("base input,both,match,wrong open/close/range",tally[:6].tolist())
    print("sides two,tie,up,down,timed,endpoints",tally[6:].tolist())
    out.show(annual=tuple(out.records),detail=tuple(out.records))


if __name__=="__main__":
    run(load(raw=True))
