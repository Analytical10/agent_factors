"""E019 深入 1. 等长半日，保留四个时段净变动的局部重排。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e019_01 import extremes,shuffled


def local(x,rng,n=24):
    parts = np.diff(x,axis=1).reshape(len(x),4,29)
    out = np.zeros((len(x),2))
    for _ in range(n):
        order = rng.random(parts.shape).argsort(axis=2)
        dx = np.take_along_axis(parts,order,axis=2).reshape(len(x),116)
        path = np.zeros_like(x)
        np.cumsum(dx,axis=1,out=path[:,1:])
        assert np.array_equal(path[:,::29],x[:,::29]-x[:,0,None])
        out += extremes(path)
    return out/n


def run(d):
    panel(d)
    rng,sub = np.random.default_rng(1911),np.random.default_rng(1912)
    rows,missing = [],[]
    total = 0
    for no,t in enumerate(d.eligible.index[3::5]):
        try:
            bars = d.minutes(t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        tm = bars["close"].index
        minute = tm.hour*60+tm.minute
        assert (len(tm)==241 and (minute[1:121]==np.arange(570,690)).all()
                and (minute[121:]==np.arange(780,900)).all())
        total += len(bars["close"].columns)
        for tag,start in (("am",1),("pm",121)):
            y,v,a = [bars[k].to_numpy(float)[start:start+117] for k in ("close","volume","amount")]
            ok = ((v>0)&(a>0)&(y>0)&np.isfinite(y)&(abs(100*y-np.rint(y*100))<=.02)).all(axis=0)
            if not ok.any():
                print("empty",t.date(),tag,len(ok),"min active",int(((v>0)&(a>0)).sum(axis=1).min()),
                      "zero labels",list(tm[start:start+117][((v>0)&(a>0)).sum(axis=1)==0].strftime("%H:%M")),
                      "bad prices",int(((y<=0)|~np.isfinite(y)|(abs(100*y-np.rint(y*100))>.02)).sum()),flush=True)
                continue
            x = np.rint(100*y[:,ok].T).astype(np.int64)
            actual,allnull,localnull = extremes(x),shuffled(x,rng),local(x,sub)
            row = pd.DataFrame({"t":t,"s":bars["close"].columns[ok],"tag":tag})
            for key,m in (("actual",actual),("global",allnull),("local",localnull)):
                row[key+"0"],row[key+"1"] = m[:,0],m[:,1]
            rows.append(row)
        if no==0 or (no+1)%80==0:
            print(no+1,t.date(),total,flush=True)
    print("missing",missing,"eligible per side",total)
    f = pd.concat(rows,ignore_index=True)
    for tag,q in f.groupby("tag"):
        print(tag,len(q),q.s.nunique(),q.t.nunique())
        for label in ("0","1"):
            print(label,"global null",100*q["global"+label].mean())
            paired(q.t,q.s,q["actual"+label],q["local"+label],"actual vs local "+label)
        paired(q.t,q.s,q.actual0+q.actual1,q.local0+q.local1,"both",annual=False)


if __name__=="__main__":
    run(load())
