"""E025 v1.1. 同日原始价与复权价比例变化的可比路径，绝不推定原因。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import report,paths,segments,logbp,fmt
from .e020_02 import residual


def inputs(d):
    h = d.daily
    C = h["close"].astype(float)
    raw = h["raw_close"].astype(float)
    ratio = C/raw
    move = logbp(ratio,ratio.shift())
    field = logbp(h["adj_factor"],h["adj_factor"].shift())
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    mv = h["float_mv"].astype(float).shift()
    yesterday = raw.shift()
    past = logbp(C.shift(),C.shift(6))
    usable = (A>0)&(mv>0)&(yesterday>0)&np.isfinite(past)&np.isfinite(move)
    changed = usable&(move>=100)&(move<500)
    base = usable&(move.abs()<=.1)
    print("ready,changed,constant",shape(usable),shape(changed),shape(base))
    print("delta vs field within 1bp",int((((move-field).abs()<=1)&changed).to_numpy().sum()),"of",int(changed.to_numpy().sum()))
    p = np.log(mv.where(mv>0))
    fs = [(p,.8),(np.log(yesterday.where(yesterday>0)),.60),(np.log(A.where(A>0)),.3),(past,300)]
    return changed,base,fs,move


def describe(d,idx,fs,move,detail=True):
    h = d.daily
    i,u,v = idx
    if not len(i):
        print("empty")
        return
    t,s = d.eligible.axes
    months = np.bincount(t[i].month,minlength=13)[1:]
    print("event months",months)
    balance(i,u,v,list(zip(["size","price","A","prior5"],[x[0] for x in fs[:4]]))+[("scale",move)])
    C = h["close"].astype(float)
    raw = h["raw_close"].astype(float)
    pre = logbp(h["open"],C.shift())
    body = logbp(C,h["open"])
    for label,k in [("T open",pre),("T body",body),("T close",pre+body),
                    ("T raw open",logbp(h["open"].astype(float)*raw/C,raw.shift()))]:
        x,y = (k.to_numpy()[i,j] for j in (u,v))
        report(d,i,u,v,x,y,label,own=False,annual=detail,detail=detail)
    sec = h["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    g,p = segments(d)
    paths(d,i,u,v,1,parts=(g,p))
    for label,f in [("gap",g),("post",p)]:
        adj = residual(f,sec)
        report(d,i,u,v,adj[i,u],adj[i,v],"sector "+label,annual=label=="post")
    later = move.shift(-1).to_numpy()
    k = np.isfinite(later[i,u]+later[i,v])
    print("next shifts",*[np.sum((abs(later[i,j])>.1)&k) for j in (u,v)])


def run(d):
    panel(d)
    a,b,fs,move = inputs(d)
    describe(d,match(a,b,fs,1),fs,move)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
