"""E052 深入 2。同日其他股票的两侧邻线，分开极值到达与严格越过。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e052_01 import START,rows,raw,METRICS


def intraday(f):
    data = {k:v.to_numpy() for k,v in f.items()}
    i = np.flatnonzero(data["off"]==0)
    stocks = data["stock"]
    def costs(off):
        u = np.flatnonzero(data["off"]==off)
        ok = stocks[i,None]!=stocks[u]
        def same(z):
            return z[i,None]==z[u]
        ok &= same(data["side"])&same(data["earlier"])&same(data["minute"]<121)
        dist = np.zeros(ok.shape)
        for x,w in ((data["minute"],45),(np.log(data["price"]),.15),
                    (np.log2(data["count"]),1),(data["width"],1)):
            z = abs(x[i,None]-x[u])/w
            ok &= z<=1
            dist += z
        return u,np.where(ok,dist,np.inf)
    l,dx = costs(-1)
    r,dy = costs(1)
    out = []
    ready = np.isfinite(dx).any(axis=1)&np.isfinite(dy).any(axis=1)
    for h in np.flatnonzero(ready):
        b,c = np.flatnonzero(np.isfinite(dx[h])),np.flatnonzero(np.isfinite(dy[h]))
        if not len(b) or not len(c):
            continue
        cost = dx[h,b,None]+dy[h,c]
        cost[stocks[l[b],None]==stocks[r[c]]] = np.inf
        if not np.isfinite(cost).any():
            continue
        p,q = np.unravel_index(cost.argmin(),cost.shape)
        x,y = b[p],c[q]
        out.append((i[h],l[x],r[y]))
        dx[:,x] = dy[:,y] = np.inf
    idx = np.array(out,dtype=int).reshape(-1,3)
    assert np.unique(idx).size==idx.size
    return [f.iloc[m] for m in idx.T]


def ratios(d,a,b,c):
    ok = (a.live+b.live+c.live)==300
    for tag,mask in (("full",ok),("fresh",ok&(a.earlier==0)),("again",ok&(a.earlier==100)),
                     ("low",ok&(a.anchor<1000)),("high",ok&(a.anchor>=1000)),
                     ("up",ok&(a.side>0)),("down",ok&(a.side<0))):
        t = d.eligible.index[a.date[mask]]
        sums = np.column_stack([z.loc[mask,k].to_numpy() for z in (a,b,c) for k in ("reach","beyond")])/100
        vals = sums.sum(axis=0)
        print("events",tag,len(t),*map(int,vals))
        def result(x):
            u = x[...,0]
            v = x[...,2]+x[...,4]
            return np.where((u>0)&(v>0),100*(x[...,1]/np.maximum(u,1)-
                            (x[...,3]+x[...,5])/np.maximum(v,1)),np.nan)
        for yr in sorted(set(t.year)):
            y = sums[t.year==yr].sum(axis=0)
            print("split",tag,yr,int((t.year==yr).sum()),*map(int,y))
        for name,g in (("day",t.values),("month",t.to_period("M").asi8),
                       ("stock",a.loc[mask,"stock"].to_numpy())):
            _,p = np.unique(g,return_inverse=True)
            by = np.stack([np.bincount(p,weights=z) for z in sums.T],axis=1)
            sub = result(vals-by)
            se = np.sqrt((len(sub)-1)*np.mean((sub-sub.mean())**2))
            print("drop",tag,name,len(by),round(float(result(vals)),5),
                  round(sub.min(),5),round(sub.max(),5),round(se,5))


def record(d,a,b,c):
    out = Book(d)
    keys = np.unique(a.date)
    for k in keys:
        loc = a.date==k
        x,u,v = [z.loc[loc] for z in (a,b,c)]
        stock = x.stock.to_numpy()
        assert ((stock!=u.stock.to_numpy())&(stock!=v.stock.to_numpy())&(u.stock.to_numpy()!=v.stock.to_numpy())).all()
        seen = ((x.live+u.live+v.live)==300).to_numpy()
        def add(prefix,name,mask,ref=None):
            y = .5*(u[name]+v[name]) if ref is None else ref[name]
            use = mask if name in ("live","earlier","count","price","width") else mask&seen
            out.add(prefix+name,k,stock[use],x[name].to_numpy()[use],y.to_numpy()[use])
        for item in METRICS:
            add("",item,np.ones(len(stock),bool))
        whole = (x.anchor%100==0).to_numpy()
        up = (x.side>0).to_numpy()
        low = (x.anchor<1000).to_numpy()
        for name,keep in (("whole",whole),("half",~whole),("up",up),("down",~up),
                          ("low",low),("high",~low),("fresh",x.earlier.to_numpy()==0),
                          ("repeat",x.earlier.to_numpy()!=0)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,keep)
        for name,ref in (("before",u),("after",v)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,np.ones(len(stock),bool),ref)
    out.show(annual=tuple(out.records),detail=("reach","equal","beyond","close","finish","back",
              "net","wholeequal","halfequal","wholebeyond","halfbeyond","freshbeyond","repeatbeyond"))


def run(d):
    panel(d)
    dates = range(2,len(d.eligible),3)
    allrows,selected = [],[[],[],[]]
    totals = np.zeros(5,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        f,cnt = rows(m,k,ids,START)
        totals += cnt
        allrows.append(f)
        for dest,part in zip(selected,intraday(f)):
            dest.append(part)
        if seq%100==0:
            print("read",seq,len(dates),totals.tolist(),flush=True)
    print("days",len(dates),missing)
    print("totals",totals.tolist())
    raw(pd.concat(allrows,ignore_index=True))
    a,b,c = [pd.concat(items,ignore_index=True) for items in selected]
    print("matched",len(a),a.stock.nunique(),a.date.nunique(),b.stock.nunique(),c.stock.nunique())
    for name,v in (("left",b),("right",c)):
        assert (a.earlier==v.earlier).all() and (a.side==v.side).all()
        print("balance",name,*(round(abs(x-y).mean(),4) for x,y in
              ((a.minute,v.minute),(np.log(a.price),np.log(v.price)),
               (a.width,v.width),(np.log(a["count"]),np.log(v["count"])))))
    ratios(d,a,b,c)
    record(d,a,b,c)


if __name__=="__main__":
    run(load())
