"""E021 深入 1. 互换识别与观察股票，增加历史行业敏感度和成交对照。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e021_01 import inputs,diagnose
from .daily_pairs import match,balance
from .paired import panel,shape
from .event_paths import report,segments
from .e002_01 import relative


def exposure(z,m):
    a = pd.DataFrame(z).shift().rolling(60)
    b = pd.DataFrame(m).shift()
    var = b.rolling(60).var()
    return (a.cov(b)/var.where(var>0)).to_numpy()


def run(d):
    panel(d)
    slow,normal,fs,ind,z,m,r = inputs(d,parity=1)
    beta = exposure(z,m)
    L = relative(d.daily["amount"]).to_numpy()
    more = [(beta,.25),(L,.35)]
    ok = np.isfinite(beta)&np.isfinite(L)
    print("history available",shape(slow&ok),shape(normal&ok))
    g,p = segments(d)
    for k,criteria in enumerate([fs,fs+more]):
        idx = match(slow,normal,criteria,1,ind)
        i,u,v = idx
        print("match version",k,len(i))
        if not len(i):
            continue
        q = np.sign(m[i,u])
        balance(i,u,v,[("exposure",beta),("relative",L)])
        if k==1:
            diagnose(d,idx,ind,z,m,r,criteria)
        else:
            for nm,series in [("gap",g),("post",p)]:
                x,y = [q*series[i,j] for j in (u,v)]
                ok = report(d,i,u,v,x,y,"base "+nm,annual=nm=="post",detail=nm=="post")
                for sign in (-1,1):
                    a = ok&(q==sign)
                    print(sign,(q==sign).sum(),a.sum(),np.round([x[a].mean(),y[a].mean(),(x-y)[a].mean()],3))
        for name,X in [("gap",g),("post",p)]:
            report(d,i,u,v,X[i,u],X[i,v],"natural "+name,annual=name=="post",detail=name=="post",own=False)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
