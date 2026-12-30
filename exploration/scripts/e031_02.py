"""E031 深入 1. 同一配对以两个不交叠的同股历史区间核对。"""
import numpy as np
from exploration.data import load
from .e031_01 import inputs
from .e020_02 import residual
from .paired import panel
from .event_paths import report,segments
from .daily_pairs import match


def run(d):
    panel(d)
    a,b,fs,stats = inputs(d)
    i,u,v = match(a,b,fs,5)
    assert i.min()>=24
    sec = d.daily["industry"].to_numpy()
    for name,f in zip(("gap","post"),segments(d)):
        # 每行值对应下一交易日，取 T-9 至 T-5 和 T-23 至 T-10。
        for lab,lo,hi in [("near",5,9),("far",10,23)]:
            def before(z,j):
                return np.mean(z[i[:,None]-np.arange(lo+1,hi+2),j[:,None]],axis=1)
            x,y = (before(f,k) for k in (u,v))
            assert np.isfinite(x+y).all()
            report(d,i,u,v,x,y,lab+" before "+name,annual=True,detail=True)
            report(d,i,u,v,f[i,u]-x,f[i,v]-y,lab+" net "+name)
        r = residual(f,sec)
        x,y = [r[i,j]-np.mean(r[i[:,None]-np.arange(6,11),j[:,None]],axis=1) for j in (u,v)]
        report(d,i,u,v,x,y,"sector net "+name)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
