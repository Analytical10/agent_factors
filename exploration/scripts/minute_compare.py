"""分钟事件的同股对照汇总。只保留当日总量和逐股累计，不保存行情。"""
import numpy as np


def fixed(*args):
    return " ".join(f"{x:.5f}" for x in args)


def grid(d,k,extra):
    day = d.eligible.index[k]
    bars = d.minutes(day,extra=extra)
    ids = np.flatnonzero(d.eligible.iloc[k].to_numpy())
    idx = bars["close"].index
    assert all(f.index.equals(idx) and f.columns.equals(d.eligible.columns[ids]) for f in bars.values())
    times = np.asarray(idx.hour*60+idx.minute)
    assert np.array_equal(times,np.r_[565,570:690,780:900])
    return ids,{name:f.to_numpy(float) for name,f in bars.items()}


def cents(p):
    delta = p*100
    ticks = np.rint(delta)
    return ticks,np.isfinite(p)&(p>0)&(abs(ticks-delta)<=.02)


def valid_count(v,a,n):
    finite = np.isfinite(v)&np.isfinite(a)&np.isfinite(n)
    positive = finite&(v>0)&(a>0)&(n>0)&(n<=v)&(n==np.rint(n))
    zero = finite&(v==0)&(a==0)&(n==0)
    return positive,zero


def jack(n,x,g):
    _,idx = np.unique(g,return_inverse=True)
    if idx.max()==0:
        return (np.nan,)*3
    nn = np.bincount(idx,weights=n)
    xx = np.bincount(idx,weights=x)
    r = (x.sum()-xx)/(n.sum()-nn)
    return r.min(),r.max(),np.sqrt((len(r)-1)*np.mean((r-r.mean())**2))


class Book:
    """加入同一判断单元中同时可见的 x、y。无对照的水平量以 y=0 标记。"""
    def __init__(self,d):
        self.t,self.s = d.eligible.axes
        self.records = {}

    def add(self,key,k,ids,x,y=None):
        a = np.asarray(x,float).ravel()
        ids = np.asarray(ids)
        if not len(a):
            return
        b = np.zeros_like(a) if y is None else np.asarray(y,float).ravel()
        assert a.shape==b.shape==ids.shape and np.isfinite(a+b).all()
        assert (ids>=0).all() and (ids<len(self.s)).all()
        if key not in self.records:
            self.records[key] = (np.zeros((len(self.t),4)),np.zeros((len(self.s),2)),np.zeros(len(self.t)))
        days,stocks,sd = self.records[key]
        n = np.bincount(ids,minlength=len(self.s))
        z = a-b
        assert days[k,0]==0
        days[k] = [len(a),a.sum(),b.sum(),(z>0).sum()]
        sd[k] = np.count_nonzero(n)
        stocks[:,0] += n
        stocks[:,1] += np.bincount(ids,weights=z,minlength=len(self.s))

    def show(self,annual=(),detail=()):
        for key,(days,stocks,sd) in self.records.items():
            valid = days[:,0]>0
            t = self.t[valid]
            n,x,y,positive = days[valid].T
            z = x-y
            ns,xs = stocks[stocks[:,0]>0].T
            assert ns.sum()==n.sum() and np.isclose(xs.sum(),z.sum(),atol=1e-5)
            print("obs",key,int(n.sum()),len(ns),len(t),int(sd.sum()),fixed(
                x.sum()/n.sum(),y.sum()/n.sum(),z.sum()/n.sum(),100*positive.sum()/n.sum()))
            if key in annual:
                for year in sorted(set(t.year)):
                    m = t.year==year
                    print("yr",key,year,int(n[m].sum()),int(m.sum()),fixed(
                        x[m].sum()/n[m].sum(),y[m].sum()/n[m].sum(),z[m].sum()/n[m].sum()))
            if key in detail:
                print("group",key,int((xs>0).sum()),int((z>0).sum()),
                      fixed((xs/ns).mean(),(z/n).mean(),*jack(n,z,t.values),
                            *jack(n,z,t.to_period("M").asi8)))
