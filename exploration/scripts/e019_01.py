"""E019. 半日极值靠近两端的频率与同一增量集合随机重排对照。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired


def extremes(x):
    # 每一条路径的并列高点与并列低点分别平分一次权重。
    def edge(eq):
        total = eq.sum(axis=-1)
        return np.stack((eq[...,:10].sum(axis=-1)/total,
                         eq[...,-10:].sum(axis=-1)/total),axis=-1)
    top = edge(x==x.max(axis=-1,keepdims=True))
    bottom = edge(x==x.min(axis=-1,keepdims=True))
    return (top+bottom)/2


def segments(d,t):
    bars = d.minutes(t)
    ts = bars["close"].index
    minute = ts.hour*60+ts.minute
    assert (len(ts)==241 and (minute[1:121]==np.arange(570,690)).all()
            and (minute[121:]==np.arange(780,900)).all())
    y,v,a = [bars[k].to_numpy(float) for k in ("close","volume","amount")]
    codes = bars["close"].columns
    for tag,start in (("am",1),("pm",121)):
        sl = slice(start,start+120)
        cents = y[sl]*100
        ok = ((v[sl]>0)&(a[sl]>0)&(cents>0)&np.isfinite(cents)&
              (abs(cents-np.rint(cents))<=.02)).all(axis=0)
        values = np.rint(cents[:,ok].T).astype(np.int64)
        yield tag,codes[ok],values,len(codes)


def shuffled(x,rng,n=24,block=1):
    dx = np.diff(x,axis=1)
    assert dx.shape[1]%block==0
    increments = dx.reshape(len(dx),-1,block)
    out = np.zeros((len(dx),2))
    for _ in range(n):
        order = rng.random(increments.shape[:2]).argsort(axis=1)
        delta = increments[np.arange(len(dx))[:,None],order].reshape(len(dx),-1)
        path = np.zeros_like(x)
        np.cumsum(delta,axis=1,out=path[:,1:])
        assert np.array_equal(path[:,-1],x[:,-1]-x[:,0])
        out += extremes(path)
    return out/n


def study(d,offset,n=24,block=1):
    panel(d)
    rng = np.random.default_rng(1901+offset)
    rows,missing = [],[]
    total = 0
    for no,t in enumerate(d.eligible.index[offset::5]):
        try:
            for tag,codes,x,size in segments(d,t):
                if tag=="am":
                    total += size
                if not len(x):
                    continue
                actual = extremes(x)
                control = shuffled(x,rng,n=n,block=block)
                rows.append(pd.DataFrame({"t":t,"s":codes,"part":tag,
                     "early":actual[:,0],"late":actual[:,1],"early_c":control[:,0],
                     "late_c":control[:,1]}))
        except FileNotFoundError:
            missing.append(str(t.date()))
        if no==0 or (no+1)%50==0:
            print(no+1,t.date(),total,flush=True)
    print("raw per half",total,"file gaps",missing)
    f = pd.concat(rows,ignore_index=True)
    for tag,g in f.groupby("part"):
        print(tag,"n",len(g),g.s.nunique(),g.t.nunique())
        paired(g.t,g.s,g.early+g.late,g.early_c+g.late_c,"endpoints")
        for name in ("early","late"):
            paired(g.t,g.s,g[name],g[name+"_c"],name,annual=False)


def run(d):
    study(d,0)


if __name__=="__main__":
    run(load())
