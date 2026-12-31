"""E058 深入 1。固定均价方向与样本，区分收盘同价股数和两侧相对多数。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,Book
from .e045_01 import days
from .e058_01 import clean,bounds


def measure(p,price,h,l,c,mu,v,err):
    sign = np.sign(price-p)
    w = v/v.sum(axis=0)
    lo = np.where(sign>0,l-p,p-h)
    hi = np.where(sign>0,h-p,p-l)
    lo,hi,y = [np.where(v>0,f,0.) for f in (lo,hi,sign*(mu-p))]
    def avg(x):
        return (w*x).sum(axis=0)
    x,z = bounds(lo,hi,y,err)
    j,k = bounds(-hi,-lo,-y,err)
    a,b,r,t = [avg(f) for f in (x,z,j,k)]
    eps = 1e-10
    floor = np.maximum(0.,1-z-k)
    rest = 1-avg(floor)
    assert (rest>0).all() and (a+t<=1+1e-9).all() and (b+r<=1+1e-9).all()
    assert (x+j+floor<=1+1e-9).all()
    known = (lo==0)&(hi==0)
    final = np.arange(len(w))[:,None]>=238
    assert (known<=floor+1e-9).all()
    yes,no = a>.5+eps,b<.5-eps
    opp = r>.5+eps
    both = no&(t<.5-eps)
    more,less = a>t+eps,b<r-eps
    yes2,no2 = a>rest*.5+eps,b<rest*.5-eps
    assert (~yes|yes2).all() and (~no2|no).all()
    assert (~opp|no2).all() and (~opp|less).all()
    assert (~yes|more).all() and (~less|no).all()
    assert (~yes2|more).all()
    last = avg(sign*(c-p)>0)
    false = ((last>.5+eps)&no)|((last<=.5+eps)&yes)
    out = dict(span=b-a,yes=yes,no=no,unc=~(yes|no),opp=opp,both=both,
               either=no&~both&~opp,floor=1-rest,cap=1-a-r,flat=avg(known),
               last=avg(known&final),other=avg(known&~final),more=more,less=less,
               yes2=yes2,no2=no2,drop=no&~no2,flip=no&yes2,strong=no&more,
               outside=(last<a-1e-9)|(last>b+1e-9),false=false)
    return {k:100.*x for k,x in out.items()}


def run(d):
    panel(d)
    out = Book(d)
    f = days(d)
    dates = range(1,len(d.eligible),3)
    missing = []
    tally = np.zeros(9,np.int64)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        (u,p,price,h,l,c,mu,v),n = clean(m,f,k,ids)
        keep = abs(price-p)>.1+1e-9
        tally[:8] += n
        tally[8] += keep.sum()
        if not keep.any():
            continue
        u,p,price,h,l,c,mu,v = (a[...,keep] for a in (u,p,price,h,l,c,mu,v))
        small,wide = [measure(p,price,h,l,c,mu,v,e) for e in (.02,.10)]
        for key in ("yes","no","opp","both","floor","more","less","outside","false"):
            assert (wide[key]<=small[key]+1e-7).all()
        low = p<1000
        far = abs(10000*np.log(price/p))>=50
        groups = [("",np.ones_like(low)),("L",low),("H",~low)]
        for name,sel in groups:
            for key,x in wide.items():
                out.add(name+key,k,u[sel],x[sel],small[key][sel])
        for name,sel in (("NL",low&~far),("NH",~low&~far),("FL",low&far),("FH",~low&far)):
            for key in ("no","opp","both","floor","last","other","no2","less","strong"):
                out.add(name+key,k,u[sel],wide[key][sel])
        if seq%100==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",tally.tolist())
    detail = [n+k for n in ("","L","H") for k in ("no","opp","both","floor","no2","less","strong","false")]
    out.show(annual=tuple(out.records),detail=tuple(detail))


if __name__=="__main__":
    run(load(raw=True))
