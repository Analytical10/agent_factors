"""E062。当前合格股票的连续历史条件，分开孤立缺口和同期抽样偏移。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book
from .event_paths import delete,logbp
from .e054_02 import add


def history(z,w):
    # 每行只合计前 w 日，不含当日。
    a = np.zeros(z.shape,np.int64)
    p = np.vstack((np.zeros((1,z.shape[1]),np.int64),np.cumsum(z,axis=0,dtype=np.int64)))
    a[w:] = p[w:-1]-p[:-w-1]
    return a


def masks(d,w):
    e = d.eligible.to_numpy(bool)
    k = np.arange(len(e))[:,None]
    now = e&(k>=61)
    prior = np.zeros_like(e)
    prior[1:] = e[:-1]
    exit0 = prior&~e
    cnt = prior.sum(axis=1,keepdims=True)
    miss = exit0.sum(axis=1,keepdims=True)
    mass = (cnt-prior>0)&(10*(miss-exit0)>=cnt-prior)
    gaps = history(~e,w)
    broad = history(mass&~e,w)
    single = now&(gaps==1)
    many = now&(gaps>=2)
    keep = now&(gaps==0)
    lose = now&~keep
    assert np.array_equal(single|many,lose)
    assert not (broad>gaps).any()
    return dict(all=now,keep=keep,lose=lose,one=single,big=single&(broad==1),
                other=single&(broad==0),many=many,anyBig=lose&(broad>=1))


def values(d):
    h = d.daily
    cap = h["float_mv"].astype(float)
    cash = h["amount"].astype(float)
    return {"amp":logbp(h["high"],h["low"]).to_numpy(),"body":abs(logbp(h["close"],h["open"])).to_numpy(),
            "rate":(10*cash/cap.where(cap>0)).to_numpy(),"size":np.log(cap.where(cap>0)).to_numpy()}


def daily(d,key,mask,field):
    ok = mask&np.isfinite(field)
    n = ok.sum(axis=1)
    return np.divide(np.where(ok,field,0.).sum(axis=1),n,out=np.full(len(n),np.nan),where=n>0)


def dates(d,key,x,y):
    ok = np.isfinite(x+y)
    if not ok.any():
        return
    a,b = x[ok],y[ok]
    z = a-b
    t = d.eligible.index[ok]
    def row(yr,m):
        print("date",key,yr,m.sum()," ".join(f"{v:.5f}" for v in
            (a[m].mean(),b[m].mean(),z[m].mean(),np.median(z[m]),100*(z[m]>0).mean())))
    row(0,np.ones(len(t),bool))
    for yr in np.unique(t.year):
        row(yr,t.year==yr)
    if len(t)>1:
        print("jack",key," ".join(f"{v:.5f}" for v in (*delete(z,t.values),*delete(z,t.to_period("M").asi8))))


def source(d,w,mask,prefix):
    e = d.eligible.to_numpy(bool)
    index = np.arange(len(e))[:,None]
    pos = history(index*(~e),w)
    i,j = np.where(mask)
    if not len(i):
        return
    lag = pos[i,j]
    assert (i>lag).all() and (i<=lag+w).all() and not e[lag,j].any()
    days,counts = np.unique(lag,return_counts=True)
    top = days[counts.argmax()]
    print("source",prefix,len(i),len(days),str(d.eligible.index[top].date()),counts.max(),
          len(np.unique(j[lag==top])),len(np.unique(i[lag==top])))
    print("bracket",prefix,(e[lag-1,j]&e[lag+1,j]).sum(),(lag==i-1).sum(),(lag==i-w).sum())


def run(d):
    panel(d)
    out = Book(d)
    f = values(d)
    e = d.eligible.to_numpy(bool)
    prev = e[:-1]
    rate = (prev&~e[1:]).sum(axis=1)/prev.sum(axis=1)
    print("large days",[(str(d.eligible.index[k+1].date()),round(100*float(rate[k]),3))
                         for k in np.flatnonzero(rate>=.1)])
    for w in (20,60):
        tag = str(w)
        g = masks(d,w)
        n = g["all"].sum(axis=1)
        print("groups",w,[(k,int(m.sum())) for k,m in g.items()])
        for k in ("one","big","other"):
            source(d,w,g[k],tag+k)
        for k,mask in g.items():
            j,u = np.where(mask)
            if not len(j):
                continue
            for field,x in f.items():
                a = x[j,u]
                valid = np.isfinite(a)
                if valid.any():
                    add(out,tag+k+field,j[valid],u[valid],a[valid])
            if k!="all":
                ii,jj = np.where(g["all"])
                add(out,tag+k+"pct",ii,jj,100.*mask[ii,jj])
        prior = g["keep"].sum(axis=1)
        rel = prior/np.maximum(n,1)
        at = np.flatnonzero(n>0)
        t = at[rel[at].argmin()]
        print("coverage",w,len(at),int((prior[at]>0).sum()),int((2*prior[at]<n[at]).sum()),
              str(d.eligible.index[t].date()),prior[t],n[t])
        for name,field in f.items():
            means = {k:daily(d,k,mask,field) for k,mask in g.items()}
            for key in ("all","lose","one","big","other","many"):
                dates(d,tag+name+key,means["keep"],means[key])
    out.show(annual=tuple(out.records),detail=tuple(k for k in out.records if k.endswith("pct")))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",)))
