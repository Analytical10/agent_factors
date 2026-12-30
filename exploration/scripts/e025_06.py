"""E025 深入 4. 对 2022 年六七月内外反差做前后同行分解。"""
import numpy as np
from exploration.data import load
from .e025_05 import sample
from .event_paths import segments,report
from .e020_02 import residual
from .paired import panel


def run(d):
    panel(d)
    i,u,v = sample(d)
    t = d.eligible.index[i]
    peak = np.isin(t.month,[6,7])
    sec = d.daily["industry"].to_numpy()
    base = t.year!=2022
    whole = np.ones(len(i),bool)
    for label,f in zip(["gap","post"],segments(d)):
        r = residual(f,sec)
        def diff(z,a):
            return z[i,a]-np.mean(z[i[:,None]-np.arange(2,7),a[:,None]],axis=1)
        x,y = [diff(r,j) for j in (u,v)]
        rawx,rawy = [diff(f,j) for j in (u,v)]
        for name,k in [("all",whole),("peak",peak),("out",~peak),("drop22",base),
                       ("peak ex22",base&peak),("out ex22",base&~peak)]:
            show = name in ("all","peak","out")
            report(d,i[k],u[k],v[k],x[k],y[k],name+" adjusted "+label,
                   annual=show,detail=label=="post" or name=="all")
            z = k&np.isfinite(x+y)
            report(d,i[z],u[z],v[z],rawx[z],rawy[z],name+" paired raw "+label,
                   annual=(label=="post" and show),detail=False,own=False)
        print("unavailable peers event/control",np.sum(np.isfinite(rawx)&~np.isfinite(x)),
              np.sum(np.isfinite(rawy)&~np.isfinite(y)))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
