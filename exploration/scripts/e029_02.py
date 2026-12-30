"""E029 深入 1. 互换股票，核对行业日计数与广度，检验前置差异。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import delete,fmt,logbp
from .daily_pairs import match
from .e029_01 import inputs,check


def incidence(d,m,sec,fs):
    t,s = d.eligible.axes
    calm = ((abs(m["industry"])<=60)&(abs(fs[0][0]-m["outside"])<=100)
            &np.isfinite(fs[2][0])&np.isfinite(np.asarray(fs[3][0])+np.asarray(fs[4][0])))
    i,u = np.where(calm)
    frame = pd.DataFrame({"i":i,"sector":sec[i,u],"n":m["n"][i,u],
                          "frac":m["frac"][i,u],"strong":m["strong"][i,u],"weak":m["weak"][i,u]})
    f = frame.drop_duplicates(["i","sector"])
    print("stock-days vs sector-days",len(frame),len(f))
    for label,k in [("all",f),("same breadth",f[(f.frac>=.45)&(f.frac<=.55)])]:
        x,y = k.strong.to_numpy(),k.weak.to_numpy()
        z = x-y
        days = t[k.i]
        print("incidence",label)
        for yr in [0,*np.unique(days.year)]:
            a = days.year==yr if yr else np.ones(len(k),bool)
            print("inc",yr,a.sum(),k.sector[a].nunique(),days[a].nunique(),
                  (z[a]>=.2).sum(),(z[a]<=-.2).sum(),fmt(x[a].mean(),y[a].mean(),z[a].mean()))
        codes = pd.factorize(k.sector)[0]
        per = pd.Series(z).groupby(codes).mean()
        print("positive,sector mean,delete industry,day,month",int((per>0).sum()),
              fmt(per.mean(),*delete(z,codes),*delete(z,days.values),
                  *delete(z,days.to_period("M").asi8)))


def run(d):
    panel(d)
    a,b,m,fs,sec = inputs(d,parity=1)
    incidence(d,m,sec,fs)
    pre = d.daily["close"]
    prior = logbp(pre.shift(),pre.shift(6))
    for name,features in [("swapped",fs),("controlled",fs+[(m["frac"],.10),(prior,250)])]:
        print(name)
        check(d,match(a,b,features,1),m,features,sec)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
