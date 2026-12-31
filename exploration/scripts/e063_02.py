"""E063 深入 1。昨日和今日两套历史中位量同时确认新低量，再配近前置量价。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e046_01 import count
from .daily_pairs import match,balance
from .e063_01 import setup,observe


def run(d):
    panel(d)
    a,b,z,q,fs = setup(d)
    vol = d.daily["volume"].astype(float)
    base = vol.shift(2).rolling(20).median()
    z["lastBase"] = prior = (vol.shift()/base.where(base>0)).to_numpy()
    z["check"] = check = (vol/base.where(base>0)).to_numpy()
    z["dayVsYesterday"] = (vol/vol.shift()).to_numpy()
    complete = np.isfinite(prior+check)&(prior>0)&(check>0)
    ok = complete&(prior>.75)&(z["oldVol"]>.75)
    new = (check<=.75)
    normal = (check>=.90)&(check<=1.10)
    kept = []
    for name,m,inside in (("event",a,new),("control",b,normal)):
        # 总数后第二项含两套中任一套将昨日划为低量的情形。
        yesterday = complete&~ok
        shifts = ok&~inside
        sample = m&ok&inside
        parts = [m&~complete,m&yesterday,m&shifts,sample]
        assert np.array_equal(sum(np.int64(x) for x in parts),m)
        print("attribution",name,count(m),*[count(x) for x in parts])
        for sign in (1,-1):
            print("ready2",name,sign,count(sample&(q==sign)))
        kept.append(sample)
    z["lnYesterday"] = np.log(z["oldVol"])
    z["lnRecent"] = np.log(z["recent"])
    more = (("lnYesterday",.30),("lnRecent",.25),("prior",150))
    fs = fs+[(z[key],w) for key,w in more]
    i,u,v = match(*kept,fs,1,equal=q)
    for x,w in fs:
        assert np.all(abs(x[i,u]-x[i,v])<=w+1e-8)
    if len(i):
        balance(i,u,v,[(key,z[key]) for key,w in more])
    observe(d,(i,u,v),q,z)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
