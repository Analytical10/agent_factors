"""E031. 五日净变动相近但隔夜和日内累计方向相反时的分段延续。"""
import numpy as np
from exploration.data import load
from .event_paths import logbp,segments,paths,report
from .daily_pairs import match,balance
from .paired import panel,shape
from .e020_02 import residual


def inputs(d):
    h = d.daily
    C = h["close"]
    gap,body = logbp(h["open"],C.shift()),logbp(C,h["open"])
    G,B = [r.rolling(5).sum() for r in (gap,body)]
    net = G+B
    diff = (net-logbp(C,C.shift(5))).abs().to_numpy()
    print("max identity error",np.nanmax(diff))
    assert np.nanmax(diff)<1e-6
    R = logbp(h["high"],h["low"])
    A = R.shift(5).rolling(20).mean()
    amt = h["amount"].astype(float)
    L = np.log(amt.rolling(5).mean()/amt.shift(5).rolling(20).mean())
    raw = h["raw_close"].astype(float)
    valid = (A>0)&np.isfinite(net+L)&(net.abs()<=300)&(raw>0)
    a,b = valid&(G>=100)&(B<=-100),valid&(G<=-100)&(B>=100)
    print("valid,overnight up/day down,overnight down/day up",shape(valid),shape(a),shape(b))
    fs = [(net,60),(gap+body,50),(np.log(raw.where(raw>0)),.5),
          (np.log(A.where(A>0)),.25),(L,.4)]
    C0 = C.shift(5)
    past = logbp(C0,C.shift(10))
    last = np.maximum(abs(gap.rolling(5).min()),abs(gap.rolling(5).max()))
    signs = (gap>0).astype(float).rolling(5).sum()
    recent = R.rolling(5).mean()
    size = np.log(h["float_mv"].astype(float).where(h["float_mv"]>0))
    stats = {"G":G,"B":B,"gap T":gap,"body T":body,"earlier5":past,
             "max abs gap":last,"n positive":signs,"recent range":recent,"size":size}
    return a,b,fs,stats


def check(d,idx,fs,stats):
    i,u,v = idx
    if not len(i):
        print("no pairs")
        return
    balance(i,u,v,list(stats.items())+list(zip(["net","last","price","range","activity"],
            [f[0] for f in fs[:5]])))
    sec = d.daily["industry"].to_numpy()
    print("same industry",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,1,parts=(g,p))
    for lab,z in [("gap",g),("post",p)]:
        r = residual(z,sec)
        report(d,i,u,v,r[i,u],r[i,v],"sector "+lab)
    # 五日前的连续区段作为事前水平诊断，终点 T-9 到 T-5。
    h = d.daily
    for label,raw in [("gap",logbp(h["open"],h["close"].shift())),
                      ("post",logbp(h["close"],h["open"]))]:
        f = raw.shift(5).rolling(5).mean().to_numpy()
        report(d,i,u,v,f[i,u],f[i,v],"prior "+label,annual=False,detail=False)


def run(d):
    panel(d)
    a,b,fs,stats = inputs(d)
    check(d,match(a,b,fs,5),fs,stats)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
