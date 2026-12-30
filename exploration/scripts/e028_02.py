"""E028 深入 1. 换一批事件日，比较末半小时变动相近与原配对。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e028_01 import timing,inputs,check


def run(d):
    panel(d)
    m = timing(d,np.arange(2,len(d.eligible),3))
    a,b,fs = inputs(d,m)
    idx = match(a,b,fs,1)
    print("original")
    check(d,idx,m,fs)
    alt = fs+[(m["last30"],20)]
    other = match(a,b,alt,1)
    print("last 30 matched")
    check(d,other,m,alt)
    overlap = set(zip(*idx[:2]))&set(zip(*other[:2]))
    print("same events,same pairs",len(overlap),len(set(zip(*idx))&set(zip(*other))))
    for label,arr in [("original fixed",idx),("new fixed",other)]:
        i,u,v = arr
        keep = np.asarray([(t,c) in overlap for t,c in zip(i,u)],bool)
        print(label)
        check(d,(i[keep],u[keep],v[keep]),m,fs)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
