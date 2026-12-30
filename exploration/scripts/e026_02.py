"""E026 v1.1. 相同方向的扩幅日，比较此前五日振幅收窄及平稳的股票。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .event_paths import logbp,paths,fmt,report,segments
from .daily_pairs import match,balance
from .e002_01 import relative
from .e020_02 import residual


def inputs(d):
    h = d.daily
    C = h["close"]
    R = logbp(h["high"],h["low"])
    base = R.shift(6).rolling(20).mean()
    recent = R.shift().rolling(5).mean()
    ratio = recent/base.where(base>0)
    r = logbp(C,C.shift())
    prev = logbp(C.shift(),C.shift(6))
    activity = relative(h["amount"])
    mv = h["float_mv"].astype(float).shift()
    ok = ((base>0)&(recent>0)&(mv>0)&np.isfinite(activity)&np.isfinite(prev)&
          (r.abs()>=150)&(r.abs()<400)&(R>=base))
    a,b = ok&(ratio<=.65),ok&(ratio>=.9)&(ratio<=1.1)
    print("expansion,compressed,usual",shape(ok),shape(a),shape(b))
    fs = [(r,30),(np.log(R.where(R>0)),.2),(np.log(base.where(base>0)),.25),
          (prev,200),(activity,.4),(np.log(mv.where(mv>0)),.9)]
    return a,b,fs,ratio


def check(d,idx,fs,ratio):
    i,u,v = idx
    if not len(i):
        print("empty")
        return
    h = d.daily
    close = h["close"]
    sec = h["industry"].to_numpy()
    q = np.sign(fs[0][0].to_numpy()[i,u])
    assert np.all(q==np.sign(fs[0][0].to_numpy()[i,v]))
    print("same industry",np.sum(sec[i,u]==sec[i,v]))
    balance(i,u,v,[("ratio",ratio),("ln range",fs[1][0]),("ln base",fs[2][0]),
        ("activity",fs[4][0]),("ln size",fs[5][0]),("raw price",h["raw_close"])])
    for name,z in [("prev5",fs[3][0]),("T gap",logbp(h["open"],close.shift())),
                   ("T body",logbp(close,h["open"])),("T change",fs[0][0])]:
        x,y = [q*np.asarray(z)[i,j] for j in (u,v)]
        print(name,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    g,p = segments(d)
    paths(d,i,u,v,q,parts=(g,p),groups=[("up",q>0),("down",q<0)])
    for name,z in [("gap",g),("post",p)]:
        w = residual(z,sec)
        report(d,i,u,v,q*w[i,u],q*w[i,v],"sector "+name,annual=name=="post")
    # 同组对照的后续风险量，只作方向解释的反例。
    rn = logbp(d.after("high",1),d.after("low",1)).to_numpy()
    report(d,i,u,v,rn[i,u],rn[i,v],"range next",annual=True)


def run(d):
    panel(d)
    a,b,fs,ratio = inputs(d)
    check(d,match(a,b,fs,1),fs,ratio)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
