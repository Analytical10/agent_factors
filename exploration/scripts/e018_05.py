"""E018 深入 4. 对前期跌势和 T 日收盘在振幅中的位置进行反证。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e018_01 import inputs,pair
from .e020_02 import residual
from .paired import panel,shape
from .event_paths import paths,logbp,segments,report,fmt
from .daily_pairs import match,balance


def data(d):
    c,y,R,A,L = inputs(d)
    prior = logbp(c.shift(6),c.shift())
    loc = np.log(c/d.daily["low"])/R.where(R>0)
    level = c.shift().rolling(60).min()
    base = (y<0)&(A>0)&(R>0)&np.isfinite(L)
    fs = [(y,.006),(np.log(A.where(A>0)),.25),(np.log(R.where(R>0)),.30),
          (prior,100),(loc,.10)]
    return c,y,R,A,L,prior,loc,level,base,fs


def candidates(c,level,base):
    ready = base & (np.log(c.shift()/level)>=.002)
    edge = -np.log(c/level)
    a = ready & (edge>=.0001)&(edge<=.0075)
    b = ready & (edge<=-.0001)&(edge>=-.0075)
    print("candidate",shape(a),shape(b))
    return a,b


def adjusted(d,i,u,v,fs,g,p,label):
    # 描述原配对的均值差在三项有向差为零的线性截距；无预测或选择动作。
    X = np.column_stack([np.ones(len(i))]+[(x.to_numpy()[i,u]-x.to_numpy()[i,v])/w for x,w in fs])
    month = d.eligible.index[i].to_period("M").asi8
    for s,z in [("gap",g),("post",p)]:
        dz = z[i,v]-z[i,u]
        valid = np.isfinite(dz)&np.isfinite(X).all(axis=1)
        if not valid.any():
            continue
        def coef(q):
            return np.linalg.lstsq(X[q],dz[q],rcond=None)[0][0]
        leave = np.array([coef(valid&(month!=m)) for m in np.unique(month[valid])])
        print("adjust",label,s,valid.sum(),"raw adj lo hi se",fmt(dz[valid].mean(),coef(valid),
              leave.min(),leave.max(),np.sqrt((len(leave)-1)*np.mean((leave-leave.mean())**2))))


def run(d):
    panel(d)
    c,y,R,A,L,prior,loc,level,base,fs = data(d)
    a,b = candidates(c,level,base)
    old = pair(d,-1,c,y,R,A,L)
    new = match(a,b,fs,5)
    g,p = segments(d)
    sec = d.daily["industry"].to_numpy()
    adj = residual(p,sec)
    show = [("prior",prior),("location",loc),("Tdrop",-1e4*y),
            ("distance",logbp(c.shift(),level)),("lnrel",L)]
    for label,(i,u,v) in (("old",old),("new",new)):
        print(label,len(i))
        if not len(i):
            continue
        balance(i,u,v,show)
        if label=="old":
            adjusted(d,i,u,v,[fs[j] for j in [0,3,4]],g,p,label)
            continue
        touch = (-np.log(d.daily["low"].astype(float)/level).to_numpy()[i,v]>=-1e-7)
        paths(d,i,u,v,-1,parts=(g,p),groups=[("touch",touch),("short",~touch)])
        report(d,i,u,v,-adj[i,u],-adj[i,v],"industry post")


if __name__=="__main__":
    run(load(industry=True))
