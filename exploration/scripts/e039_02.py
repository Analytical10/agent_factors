"""E039 深入 1。去除收盘匹配，重开首价跳变与同股此前普通整点跳变。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e039_01 import clocks
from .minute_compare import grid,cents,valid_count,Book
from .event_paths import report,fmt


def frames(d):
    days = list(range(21,len(d.eligible),2))
    missing,items = [],[]
    book = Book(d)
    n = np.zeros(9,np.int64)
    t = np.array([121,31,91,181])
    for ord0,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        ok,left,o,c,r,dist,single,bad = clocks(m)
        large = ok&(abs(r)>=20)&(abs(dist)>=2)
        n += [len(ids),*ok.sum(axis=1),ok.all(axis=0).sum(),single,bad,large.sum()]
        a = m["amount"][t]
        v = m["volume"][t]
        w = np.divide(100*a,v,out=np.full_like(a,np.nan),where=ok)
        low = cents(m["low"][t])[0]
        high = cents(m["high"][t])[0]
        wok = ok&(w>=low-.02)&(w<=high+.02)&(np.rint(v)==v)
        wc = np.where(wok,10000*np.log(np.where(wok,w,1)/np.where(wok,left,1)),np.nan)
        for name,x,keep in (("big",100.*large,ok),("wide",100.*((abs(wc)>=20)&(abs(w-left)>=2)),wok),
                           ("size",abs(r),ok),("wsize",abs(wc),wok)):
            g = keep.all(axis=0)
            if g.any():
                book.add(name,k,ids[g],x[0,g],x[1:,g].mean(axis=0))
        if large.any():
            y,x = np.nonzero(large)
            j = t[y]
            s = np.sign(r[y,x])
            base = left[y,x]
            def to(price):
                return 10000*s*np.log(price/base)
            prev,op_ok = cents(m["open"][j-1,x])
            hi,h_ok = cents(m["high"][j-1,x])
            lo,l_ok = cents(m["low"][j-1,x])
            prev_ok = op_ok&h_ok&l_ok&(lo<=np.minimum(prev,base))&(hi>=np.maximum(prev,base))
            prev_ok &= (m["count"][j-1,x]!=1)|(lo==hi)
            before = np.where(prev_ok,-to(np.where(prev_ok,prev,base)),np.nan)
            steps = j[:,None]+np.arange(1,5)
            pos,_ = valid_count(*(m[z][steps,x[:,None]] for z in ("volume","amount","count")))
            ends,tick_ok = cents(m["close"][steps,x[:,None]])
            all5 = (pos&tick_ok).all(axis=1)
            jump = s*r[y,x]
            last = to(c[y,x])
            fifth = np.where(all5,to(np.where(all5,ends[:,-1],base)),np.nan)
            items.append(pd.DataFrame({"k":k,"u":ids[x],"j":j,"s":s,"yr":d.eligible.index[k].year,
                         "p":base/100,"n":m["count"][j-1,x],"cnt":m["count"][j,x],
                         "prior":before,"jump":jump,"first":last-jump,"net":last,"vwap":s*wc[y,x],
                         "through":100.*(last>0),"last":fifth,"change":fifth-jump,
                         "hold":np.where(all5,100.*(fifth>0),np.nan)}))
        if ord0%120==0:
            print("read",ord0,len(days),n.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("audit n,noon,ten,eleven,two,common,one,onebad,large",n.tolist())
    book.show(annual=tuple(book.records),detail=tuple(book.records))
    if not items:
        return None
    f = pd.concat(items,ignore_index=True)
    assert len(f)==n[-1] and not f.duplicated(["k","u","j"]).any()
    for mark,flag in (("noon",f.j==121),("regular",f.j!=121)):
        x = f[flag]
        print("eligible",mark,len(x),x.u.nunique(),x.k.nunique(),x.vwap.count(),x["last"].count())
        for key in ("prior","jump","first","net","vwap","last","hold"):
            print("level",mark,key,x[key].count(),fmt(x[key].mean(),x[key].median()))
    return f


def compare(f):
    saved = {}
    pairs = []
    a = np.column_stack([f.jump.to_numpy()/5,np.log(f.p.to_numpy())/.2,np.log(f.n.to_numpy())/.7])
    for row in f.itertuples():
        key = (row.u,row.yr,row.s)
        bucket = saved.setdefault(key,[])
        if row.j!=121:
            bucket.append(row.Index)
        elif bucket:
            available = [q for q in bucket if f.k.iat[q]<row.k]
            if not available:
                continue
            delta = abs(a[available]-a[row.Index])
            cost = np.where((delta<=1).all(axis=1),delta.sum(axis=1),np.inf)
            if np.isfinite(cost).any():
                v = available[cost.argmin()]
                pairs.append((row.Index,v))
                bucket.remove(v)
    return np.array(pairs,dtype=int).reshape(-1,2).T


def crossdates(d,k,j,z,key):
    def drop(a,b):
        values = [z[keep].mean() for t in np.unique(np.r_[a,b])
                  if (keep:=(a!=t)&(b!=t)).any()]
        return (min(values),max(values)) if values else (np.nan,np.nan)
    days = d.eligible.index
    m = days.to_period("M").asi8
    print("drop",key,len(np.unique(j)),len(np.unique(np.r_[j,k])),
          fmt(*drop(k,j),*drop(m[k],m[j])))


def run(d):
    panel(d)
    f = frames(d)
    if f is None:
        return
    a,b = compare(f)
    print("matched",len(a))
    if not len(a):
        return
    x,y = [f.iloc[q].reset_index(drop=True) for q in (a,b)]
    assert (x.k>y.k).all() and (x.u==y.u).all() and (x.s==y.s).all() and (x.yr==y.yr).all()
    assert (x.j==121).all() and (y.j!=121).all() and len(np.unique(b))==len(b)
    i,u,j = x.k.to_numpy(),x.u.to_numpy(),y.k.to_numpy()
    print("controls",y.j.value_counts().to_dict(),"days",y.k.nunique(),
          "average abs gaps",fmt(abs(x.jump-y.jump).mean(),abs(np.log(x.p/y.p)).mean(),
                                 abs(np.log(x.n/y.n)).mean()))
    def show(key,mask,title,full=True):
        if not mask.any():
            return
        ax,ay = x[key].to_numpy()[mask],y[key].to_numpy()[mask]
        good = report(d,i[mask],u[mask],u[mask],ax,ay,title,annual=full,detail=full)
        if full and good.any():
            crossdates(d,i[mask][good],j[mask][good],(ax-ay)[good],title)
    for name in ("p","n","cnt","prior","jump","first","net","vwap","through","last","change","hold"):
        show(name,np.ones(len(i),bool),name,name not in ("p","n","cnt"))
    joint = (x.vwap.notna()&y.vwap.notna()&x["last"].notna()&y["last"].notna()).to_numpy()
    for tag,mask in (("full",joint),("up",x.s.to_numpy()>0),("down",x.s.to_numpy()<0),
                     ("ten",y.j.to_numpy()==31),("eleven",y.j.to_numpy()==91),("two",y.j.to_numpy()==181)):
        for name in ("jump","first","net","vwap","last"):
            show(name,mask,tag+" "+name,False)


if __name__=="__main__":
    run(load())
