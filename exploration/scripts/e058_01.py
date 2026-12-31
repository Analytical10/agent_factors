"""E058。用分钟量额和高低范围约束成交均价一侧的股数能否过半。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,Book
from .e045_01 import active,days,extremes


def bounds(lo,hi,avg,err):
    # 含零的整数区间内，正侧至少为一分。非正侧至多为零。
    lower = np.divide(avg-err,hi,out=np.zeros_like(avg),where=hi>0)
    upper = np.divide(avg+err-lo,1-lo,out=np.ones_like(avg),where=lo<=0)
    low = np.where(lo>=1,1.,np.maximum(0.,lower))
    high = np.where(hi<=0,0.,np.minimum(1.,upper))
    assert np.isfinite(low+high).all() and (low<=high+1e-9).all()
    assert (low>=0).all() and (high<=1).all()
    return np.clip(low,0,1),np.clip(high,0,1)


def clean(m,f,k,ids,err=.02):
    full,ok,o,c,h,l = active(m)
    mo,mh,ml,mc,*_ = extremes(ok,o,c,h,l)
    _,hi,lo,p,valid = (x[k,ids] for x in f)
    base = full&valid&(mh==hi)&(ml==lo)&(mc==p)
    v,a = m["volume"],m["amount"]
    mean = np.divide(a*100,v,out=np.zeros_like(a),where=ok)
    bad = ok&((mean<l-err)|(mean>h+err))
    keep = base&~bad.any(axis=0)
    j = np.flatnonzero(keep)
    def values(x):
        return np.where(ok[:,j],x[:,j],0.)
    u,b,g = values(v),values(a),p[j]
    price = 100*b.sum(axis=0)/u.sum(axis=0)
    sep = abs(price-g)>err+1e-9
    stats = [len(ids),full.sum(),base.sum(),int((base&bad.any(axis=0)).sum()),keep.sum(),sep.sum(),
             int((bad&base[None,:]).sum()),int((ok&base[None,:]).sum())]
    rows = (ids[j],g,price,values(h),values(l),values(c),values(mean),u)
    return tuple(x[...,sep] for x in rows),np.array(stats,np.int64)


def compute(p,price,h,l,c,mu,v,err=.02):
    sign = np.sign(price-p)
    w = v/v.sum(axis=0)
    y = sign*(mu-p)
    lo = np.where(sign>0,l-p,p-h)
    hi = np.where(sign>0,h-p,p-l)
    lo,hi,y = [np.where(v>0,f,0.) for f in (lo,hi,y)]
    def avg(x):
        return (w*x).sum(axis=0)
    a,b = (avg(z) for z in bounds(lo,hi,y,err))
    ra,rb = avg(lo>=1),avg(hi>=1)
    sa,sb = bounds(lo.min(axis=0),hi.max(axis=0),sign*(price-p),err)
    opposite = avg(bounds(-hi,-lo,-y,err)[0])
    last = avg(sign*(c-p)>0)
    assert np.allclose(avg(y),sign*(price-p),atol=1e-7,rtol=1e-8)
    assert (ra<=a+1e-9).all() and (rb>=b-1e-9).all()
    assert (sa<=a+1e-9).all() and (sb>=b-1e-9).all()
    assert (opposite+b<=1+1e-9).all()
    def cls(x,z):
        yes = x>.5+1e-10
        no = z<.5-1e-10
        assert not (yes&no).any()
        return yes,no,~(yes|no)
    yes,no,unknown = cls(a,b)
    dy,dn,du = cls(sa,sb)
    ry,rn,ru = cls(ra,rb)
    proxy = last>.5+1e-10
    out = {"lower":a,"upper":b,"span":b-a,"yes":yes,"no":no,"unc":unknown,"opposite":opposite>.5+1e-10,
           "daily":sb-sa,"range":rb-ra,"dayYes":dy,"dayNo":dn,"dayUnc":du,
           "barYes":ry,"barNo":rn,"barUnc":ru,"proxy":proxy,
           "falseY":proxy&no,"falseN":~proxy&yes,"outside":(last<a-1e-9)|(last>b+1e-9)}
    return {k:100.*x for k,x in out.items()}


def run(d):
    panel(d)
    out = Book(d)
    f = days(d)
    dates = range(0,len(d.eligible),3)
    missing = []
    tally = np.zeros(8,np.int64)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        (u,p,price,h,l,c,mu,v),n = clean(m,f,k,ids)
        tally += n
        if not len(u):
            continue
        values = compute(p,price,h,l,c,mu,v)
        for key,x in values.items():
            out.add(key,k,u,x)
        out.add("tightDay",k,u,values["daily"],values["span"])
        out.add("tightRange",k,u,values["range"],values["span"])
        side = price>p
        low = p<1000
        far = abs(10000*np.log(price/p))>=50
        for name,sel in (("above",side),("below",~side),("low",low),("high",~low),("near",~far),("far",far)):
            for key in ("lower","upper","span","yes","no","unc","opposite","outside","falseY","falseN"):
                out.add(name+key,k,u[sel],values[key][sel])
        if seq%100==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",tally.tolist())
    out.show(annual=tuple(out.records),detail=("yes","no","unc","opposite","outside","falseY","falseN",
              "tightDay","tightRange","nearyes","nearno","faryes","farno"))


if __name__=="__main__":
    run(load(raw=True))
