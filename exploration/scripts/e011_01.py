"""E011. 午后首分钟与其他整点第一分钟的独立窗口比较。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def windows(d,t):
    bars = d.minutes(t,extra=("open","high","low","count"))
    times,codes = bars["close"].axes
    label = times.hour*60+times.minute
    assert (len(times)==241 and (label[1:121]==np.arange(570,690)).all()
            and (label[121:]==np.arange(780,900)).all())
    idx = np.array([121,31,91,181])[:,None]+np.arange(5)
    assert np.array_equal(label[idx[:,0]],[780,600,660,840])
    o,h,l,c,v,a,n = [bars[k].to_numpy(float)[idx] for k in
                      ("open","high","low","close","volume","amount","count")]
    ok = (np.isfinite(o)&np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(l>0)
          &(l<=o)&(l<=c)&(h>=o)&(h>=c)&(v>0)&(a>0)&np.isfinite(v)&np.isfinite(a)
          &np.isfinite(n)&(n>0)&(np.rint(n)==n)&(n<=v))
    with np.errstate(divide="ignore",invalid="ignore"):
        R = np.log(h/l)*1e4
        excess = R[:,0]-R[:,1:].mean(axis=1)
        share = 100*n[:,0]/n.sum(axis=1)
    return codes,ok.all(axis=1),{"share":share,"range":R[:,0],"jump":excess,
                               "count":n[:,0],"basecount":n[:,1:].mean(axis=1)}


def run(d):
    panel(d)
    frames,missing = [],[]
    days = d.eligible.index[::5]
    for no,t in enumerate(days):
        try:
            codes,ok,values = windows(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        q = pd.DataFrame({"t":t,"s":codes})
        for k in range(4):
            q["ok"+str(k)] = ok[k]
            for tag,y in values.items():
                q[tag+str(k)] = y[k]
        frames.append(q)
        if no==0 or (no+1)%80==0:
            print("read",no+1,t.date(),"ok",ok.sum(axis=1),flush=True)
    print("missing",missing)
    f = pd.concat(frames,ignore_index=True)
    print("candidates",len(f),f.t.nunique(),f.s.nunique())
    valid = [f["ok"+str(k)] for k in range(4)]
    q = f[np.logical_and.reduce(valid)]
    for tag in ("share","range","jump","count"):
        group = [tag+str(k) for k in range(4)]
        print(tag,"own n/mean",[(int(valid[k].sum()),round(float(f.loc[valid[k],x].mean()),3))
                                 for k,x in enumerate(group)])
        print("matched means",q[group].mean().round(4).tolist())
        paired(q.t,q.s,q[group[0]],q[group[1:]].mean(axis=1),tag,scale=1,annual=tag!="count")


if __name__=="__main__":
    run(load())
