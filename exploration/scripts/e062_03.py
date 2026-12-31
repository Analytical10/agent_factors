"""E062 深入 2。按单缺口重入锁定两端，核对时间与后续连续资格选择。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e062_01 import values
from .e046_01 import count
from .event_paths import fmt,report
from .daily_pairs import match


def sample(d,z):
    e = d.eligible
    old = e.shift(2).rolling(20).sum().eq(20).to_numpy()
    prev = e.shift(1,fill_value=False).to_numpy()
    before = e.shift(2,fill_value=False).to_numpy()
    missing = before&~prev
    wide = 10*(missing.sum(axis=1,keepdims=True)-missing)>=before.sum(axis=1,keepdims=True)-before
    common = old&e.to_numpy()
    event = common&~prev&~wide
    base = common&prev
    print("pool raw",count(event),count(base))
    f = {k:pd.DataFrame(z[k]).rolling(20).mean().shift(2).to_numpy() for k in ("amp","rate","body")}
    f["size"] = pd.DataFrame(z["size"]).shift(2).to_numpy()
    f["price"] = np.log(d.daily["raw_close"].astype(float).shift(2)).to_numpy()
    fs = [(np.log(np.where(f["amp"]>0,f["amp"],np.nan)),.30),
          (np.log(np.where(f["rate"]>0,f["rate"],np.nan)),.65),(f["size"],.65),(f["price"],.65)]
    sector = d.daily["industry"].to_numpy()
    ready = np.isfinite(sum(x for x,w in fs)+sum(z.values()))&pd.notna(sector)
    print("pool ready",count(event&ready),count(base&ready))
    i,u,v = match(event&ready,base&ready,fs,59,equal=sector)
    assert (sector[i,u]==sector[i,v]).all()
    for j,(x,w) in enumerate(fs):
        delta = abs(x[i,u]-x[i,v])
        print("mad",j,fmt(delta.mean()))
        assert (delta<=w+1e-7).all()
    print("pairs",len(i),len(np.unique(u)),len(np.unique(v)),len(np.unique(i)))
    starts = np.zeros(common.shape,bool)
    starts[i,u]=True
    starts[i,v]=True
    ii,jj = np.nonzero(starts.T)
    assert ((np.diff(ii)>0)|(np.diff(jj)>=60)).all()
    return (i,u,v),f


def run(d):
    panel(d)
    z = values(d)
    (i,u,v),f = sample(d,z)
    e = d.eligible.to_numpy()
    eligible = e.astype(float)
    def read(x,lag=0):
        k = np.minimum(i+lag,len(e)-1)
        a = np.stack([x[k,j] for j in (u,v)],axis=1)
        return np.where((i+lag<len(e))[:,None],a,np.nan)
    def show(label,a,mask,detail=True):
        if mask.any():
            report(d,i[mask],u[mask],v[mask],*a[mask].T,label,annual=detail,detail=detail)
    lags = (1,5,20,60)
    allp = np.ones(len(i),bool)
    for key in f:
        show("pre"+key,read(f[key]),allp,False)
    visits = {t:read(eligible,t-1)==1 for t in lags}
    live = {t:np.logical_and.reduce([read(eligible,j)==1 for j in range(t)]) for t in lags}
    joint = np.logical_and.reduce([x.all(axis=1) for x in visits.values()])
    kept = live[60].all(axis=1)
    assert (kept<=joint).all()
    print("common",joint.sum(),kept.sum())
    for t in lags:
        a,b = visits[t].T
        left,right = live[t].T
        tail = i+t>len(e)
        visible = a&b
        print("loss",t,len(i),tail.sum(),(~a&b).sum(),(a&~b).sum(),(~a&~b&~tail).sum(),visible.sum(),
              left.sum(),right.sum(),(left&right).sum())
        for fld,key in (("amp","A"),("rate","V"),("body","B")):
            level = read(z[fld],t-1)
            past = read(f[fld])
            change = level-past
            nm = key+str(t)
            assert np.array_equal(np.isfinite(level),visits[t])
            show(nm+"raw",level,allp,False)
            show(nm+"adj",change,allp)
            show(nm+"joint",change,joint)
            show(nm+"stay",change,kept)
            if key=="A":
                show(nm+"toDate",change,left&right)
                show(nm+"return",change,visible&~(left&right))
                show(nm+"lossBase",read(z[fld]),~tail&~visible,False)
                show(nm+"seenBase",read(z[fld]),visible,False)
                if (~tail&~visible).any():
                    s = (change[visible,0]-change[visible,1]).sum()
                    print("break",t,fmt(-s/(~tail&~visible).sum()))
            if t>1 and key!="B":
                step = level-read(z[fld])
                show(nm+"delta",step,joint)
                show(nm+"staydelta",step,kept)
    for name,sel in (("eligible",i+60<=len(e)),("allobs",joint),("survive",kept),
                     ("laterloss",(i+60<=len(e))&~joint)):
        print("group",name,sel.sum(),*[len(np.unique(x[sel])) for x in (u,v,i)])


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
