"""E022. 互斥日期，改用跳变前的量价路径配对。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e022_01 import collect,candidates,describe
from .daily_pairs import match,balance
from .event_paths import segments,report


def prematch(z,fs):
    move,tick,prior,early,share = z
    r,px,A,L = [np.asarray(a) for a,w in fs]
    return [(r-move,40),(px-move/1e4,.50),(A,.25),
            (L+np.log1p(-share),.35),(prior,35),(early,15)]


def compare(d,z,fs,idx):
    i,u,v = idx
    if not len(i):
        return
    q = np.sign(z[0][i,u])
    g,p = segments(d)
    for name,f in [("base gap",g),("base post",p)]:
        report(d,i,u,v,q*f[i,u],q*f[i,v],name,annual=name.endswith("post"))


def run(d):
    panel(d)
    z = collect(d,np.arange(22,len(d.eligible),4))
    a,b,fs = candidates(d,z)
    compare(d,z,fs,match(a,b,fs,1))
    alt = prematch(z,fs)
    i,u,v = match(a,b,alt,1)
    if len(i):
        balance(i,u,v,[("pre price",alt[1][0]),("pre amount",alt[3][0])])
    describe(d,(i,u,v),z,fs)


if __name__=="__main__":
    run(load(raw=True,industry=True))
