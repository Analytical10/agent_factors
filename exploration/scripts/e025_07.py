"""E025 深入 5. 次日开盘五分钟与余下日内区间，按原配对分解。"""
import numpy as np
from exploration.data import load
from .e025_05 import sample
from .event_paths import segments,report
from .e020_02 import residual
from .paired import panel


def rest(d,ids):
    t,s = d.eligible.axes
    raw = d.daily["raw_close"].to_numpy(float)
    out = np.full(raw.shape,np.nan)
    missing = []
    total = used = 0
    assert ids.min()>=1 and ids.max()<len(t)
    for k,m in enumerate(ids):
        try:
            bars = d.minutes(t[m])
        except FileNotFoundError:
            missing.append(str(t[m].date()))
            continue
        j = np.flatnonzero(d.eligible.iloc[m].to_numpy())
        ts = bars["close"].index
        assert all(f.columns.equals(s[j]) and f.index.equals(ts) for f in bars.values())
        h = np.asarray(ts.hour*60+ts.minute)
        assert len(h)==241 and h[0]==565 and h[5]==574 and h[-1]==899
        pp,v,a = (bars[n].to_numpy(float)[[5,-1]] for n in ("close","volume","amount"))
        ok = (np.isfinite(pp+v+a)&(pp>0)&(v>0)&(a>0)).all(axis=0)
        ok &= (abs(pp[-1]-raw[m,j])<.0002)
        out[m-1,j[ok]] = 10000*np.log(raw[m,j[ok]]/pp[0,ok])
        total += len(j)
        used += ok.sum()
        if (k+1)%100==0:
            print("read",k+1,len(ids),total,used,flush=True)
    print("dates total usable missing",len(ids),total,used,missing)
    return out


def run(d):
    panel(d)
    i,u,v = sample(d)
    t = d.eligible.index[i]
    peak = np.isin(t.month,[6,7])
    sector = d.daily["industry"].to_numpy()
    base = t.year!=2022
    whole = np.ones(len(i),bool)
    ids = np.unique(i[:,None]+np.array([-5,-4,-3,-2,-1,1]))
    print("minute dates",len(ids),flush=True)
    g,p = segments(d)
    late = rest(d,ids)
    valid = np.isfinite(late+p+g)
    def hist(z,a):
        return np.mean(z[i[:,None]-np.arange(2,7),a[:,None]],axis=1)
    parts = []
    for label,z in [("gap",g),("early",p-late),("late",late),("post",p)]:
        f = np.where(valid,z,np.nan)
        r = residual(f,sector)
        a,b = f[i,u],f[i,v]
        x,y = [r[i,j]-hist(r,j) for j in (u,v)]
        parts.append(np.array([x,y]))
        report(d,i,u,v,a,b,"raw "+label,annual=True,detail=False)
        for name,k in [("full",whole),("except22",base),("peak22",~base&peak),
                       ("out22",~base&~peak)]:
            report(d,i[k],u[k],v[k],x[k],y[k],name+" net "+label,
                   annual=name=="full",detail=name=="full" or (name=="except22" and label=="late"))
    assert np.allclose(parts[1]+parts[2],parts[3],equal_nan=True,atol=1e-6)
    print("reconciled")


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
