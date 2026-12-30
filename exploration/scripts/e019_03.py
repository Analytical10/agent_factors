"""E019 基本验证技术接续。下午连续段止于 14:56，排除最后三根。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e019_01 import extremes,shuffled
from .paired import panel,paired


def segment(d,t,pm):
    bars = d.minutes(t)
    ts = bars["close"].index
    minute = ts.hour*60+ts.minute
    assert len(ts)==241 and (minute[1:121]==np.arange(570,690)).all()
    assert (minute[121:]==np.arange(780,900)).all()
    sl = slice(121,238) if pm else slice(1,118)
    y,v,a = [bars[k].to_numpy(float)[sl] for k in ("close","volume","amount")]
    ok = ((v>0)&(a>0)&(y>0)&np.isfinite(y)&(abs(y*100-np.rint(y*100))<=.02)).all(axis=0)
    return bars["close"].columns[ok],np.rint(y[:,ok].T*100).astype(np.int64)


def run(d):
    panel(d)
    rng = np.random.default_rng(1902)
    rows = []
    for ix,t in enumerate(d.eligible.index[::5]):
        codes,x = segment(d,t,True)
        actual = extremes(x)
        control = shuffled(x,rng,n=24)
        rows.append(pd.DataFrame({"t":t,"s":codes,
                    "early":actual[:,0],"late":actual[:,1],"early_c":control[:,0],
                    "late_c":control[:,1]}))
        if ix%100==0:
            print("read",ix,t.date(),len(codes),flush=True)
    q = pd.concat(rows,ignore_index=True)
    paired(q.t,q.s,q.early+q.late,q.early_c+q.late_c,"pm endpoints")
    for k in ("early","late"):
        paired(q.t,q.s,q[k],q[k+"_c"],k)


if __name__=="__main__":
    run(load())
