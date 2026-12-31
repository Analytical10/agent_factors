"""E048 深入 3。按日历分块，同股年内配先涨和后涨，分别报告方向和顺序成分。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import logbp,report
from .e046_01 import count
from .e048_03 import background


def pair(d,mask,side):
    years = d.eligible.index.year.to_numpy()
    entries = []
    for stock in np.flatnonzero(mask.any(axis=0)):
        prev = None
        pool = {1:[],-1:[]}
        for t in np.flatnonzero(mask[:,stock]):
            if years[t]!=prev:
                pool = {1:[],-1:[]}
                prev = years[t]
            q = int(side[t,stock])
            if pool[-q]:
                k = pool[-q].pop()
                first,last = (k,t) if q>0 else (t,k)
                entries.append((first,last,stock))
            else:
                pool[q].append(t)
    f,l,u = np.array(entries,int).reshape(-1,3).T
    assert (side[f,u]==-1).all() and (side[l,u]==1).all()
    assert (abs(f-l)>=2).all() and (years[f]==years[l]).all()
    assert len(set(zip(np.r_[f,l],np.r_[u,u])))==2*len(f)
    return f,l,u


def block(d,key,mask,side,up,pay,other):
    f,l,u = pair(d,mask,side)
    print("candidates",key,count(mask&(side<0)),count(mask&(side>0)),flush=True)
    print("dates",key,len(f),len(np.unique(f)),len(np.unique(l)),
          len(np.unique(np.r_[f,l])),len(np.unique(u)),(f<l).sum())
    if not len(u):
        return
    latest,old = np.maximum(f,l),np.minimum(f,l)
    mid = np.full(len(u),50.)
    def add(k,x,y,detail=True,early=False):
        report(d,old if early else latest,u,u,x,y,key+k,detail=detail,annual=True)
    def contrasts(k,value,level):
        a,b = value[f,u],value[l,u]
        add(k+"orders",a,b)
        rise = .5*(a+b)
        lead = .5*(a-b)+level
        add(k+"rise",rise,level)
        add(k+"lead",lead,level)
        if k=="vol":
            add("earlyrise",rise,level,early=True)
            add("earlylead",lead,level,early=True)
    contrasts("vol",up,mid)
    contrasts("cash",pay,mid)
    contrasts("peer",up-other,0.*mid)
    add("major",100.*(up[f,u]>50),100.*(up[l,u]>50),False)
    add("days",abs(f-l).astype(float),0.*mid,False)


def series(d):
    h = d.daily
    cl,op,raw,v,a = (h[x].astype(float) for x in ("close","open","raw_close","volume","amount"))
    r = logbp(cl,cl.shift())
    g = logbp(op,cl.shift())
    amp = logbp(h["high"],h["low"])
    adj = logbp(cl/raw,(cl/raw).shift()).abs()
    stable = (adj<=.1)&(adj.shift()<=.1)
    both = (v>0)&(v.shift()>0)&(a>0)&(a.shift()>0)
    leg = (r.abs()>=100)&(r.abs()<=500)
    eligible = stable&both
    ok = eligible&leg&(r.shift().abs()>=100)&(r.shift().abs()<=500)&(r*r.shift()<0)
    back = (ok&((r+r.shift()).abs()<=60)).to_numpy()
    vol = (100*v/(v+v.shift())).to_numpy()
    cash = (100*a/(a+a.shift())).to_numpy()
    print("all candidates",count(back))
    side = np.sign(r.to_numpy())
    strict = back&((amp-amp.shift()).abs().to_numpy()<=50)&((g+g.shift()).abs().to_numpy()<=50)
    print("strict",count(strict))
    ind = background(vol,h["industry"].to_numpy(),eligible.to_numpy(),True)
    def align(x):
        return np.where(side>0,x,100-x)
    for k,p in (("even",0),("odd",1)):
        mask = strict&(np.arange(len(strict))[:,None]%2==p)
        assert not (mask[1:]&mask[:-1]).any()
        block(d,k,mask,side,align(vol),align(cash),align(ind))


def run(d):
    panel(d)
    series(d)


if __name__=="__main__":
    run(load(raw=True,industry=True))
