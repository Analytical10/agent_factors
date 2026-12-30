"""E001 深入 1. 等人民币价差、对称整数档位与越过一档。"""
import numpy as np
from exploration.data import load
from .paired import paired, panel, shape
from .e001_01 import events


def ticks(d):
    sel, valid, g, amp, (o,h,l,c,pre) = events(d)
    rc = d.daily["raw_close"].astype(float)
    step = (c/rc)*0.01
    price = [f/step for f in (o,h,l,c,pre)]
    op,hi,lo,cl,pc = price
    aligned = (rc>0) & np.isfinite(rc)
    for f in price:
        aligned &= (f-f.round()).abs()<=0.02
    op,hi,lo,cl,pc = [f.round() for f in price]
    k = (op-pc).abs()
    ok = sel & valid & aligned & (k>0)
    inner = ok & (k>=5) & ((k+1)/pc<=0.025)
    print("tick coverage", shape(ok), shape(inner))
    return sel, ok, inner, g, (op,hi,lo,cl,pc,k)


def run(d):
    panel(d)
    sel, ok, inner, gap, prices = ticks(d)
    for sign in (1,-1):
        for tag,sample in [("grid",ok),("inner",inner)]:
            mask = sample & (sign*gap>0)
            print(sign,tag, shape(mask), "excluded", shape(sel & ~sample & (sign*gap>0)))
            i,j = np.where(mask)
            o,h,l,c,p,k = [f.to_numpy()[i,j] for f in prices]
            toward = o-l if sign>0 else h-o
            away = h-o if sign>0 else o-l
            t,s = mask.index[i], mask.columns[j]
            for extra in (0,1):
                paired(t,s,toward>=k+extra,away>=k+extra,"touch +"+str(extra),
                       annual=tag=="inner" and extra==1)
            paired(t,s,sign*(o-c)>=k+1,sign*(c-o)>=k+1,"close+1",annual=tag=="inner")
            paired(t,s,toward==k,away==k,"exact edge",annual=False)


if __name__=="__main__":
    run(load(raw=True))
