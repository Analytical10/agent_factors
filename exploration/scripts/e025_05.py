"""E025 深入 3. 按同股同段扣减事件前基准，比较集中月份内外。"""
import numpy as np
from exploration.data import load
from .e025_02 import inputs
from .event_paths import logbp,segments,report
from .daily_pairs import match
from .paired import panel


def sample(d):
    a,b,fs,move = inputs(d)
    h = d.daily
    T0 = logbp(h["open"],h["close"].shift())
    T1 = logbp(h["close"],h["open"])
    return match(a,b,fs+[(T0,40),(T1,60)],1)


def run(d):
    panel(d)
    i,u,v = sample(d)
    assert i.min()>=20
    t = d.eligible.index[i]
    peak = np.isin(t.month,[6,7])
    for lab,f in zip(("gap","post"),segments(d)):
        def before(a,first,last):
            # f[r] 终点在 r+1。负对照终点为 T-first 至 T-last。
            return np.mean(f[i[:,None]-np.arange(first,last+1)-1,a[:,None]],axis=1)
        x,y = f[i,u],f[i,v]
        for title,first,last in [("near",1,5),("far",6,15)]:
            a,b = [before(j,first,last) for j in (u,v)]
            assert np.isfinite(a+b).all()
            report(d,i,u,v,a,b,title+" before "+lab,detail=False,annual=lab=="post")
            report(d,i,u,v,x-a,y-b,title+" net "+lab,detail=True,annual=True)
            if title=="near":
                for name,k in [("peak",peak),("outside",~peak)]:
                    report(d,i[k],u[k],v[k],x[k],y[k],name+" raw "+lab,
                           detail=False,annual=False)
                    report(d,i[k],u[k],v[k],(x-a)[k],(y-b)[k],name+" net "+lab,
                           detail=lab=="post",annual=lab=="post")


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
