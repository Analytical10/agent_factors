"""E018. 已配对的收盘新低和近低股票，拆开 T+1 开盘前后路径。"""
import numpy as np
from exploration.data import load
from .e018_01 import inputs,pair
from .paired import panel
from .e020_02 import residual
from .event_paths import paths,segments,logbp,report


def run(d):
    panel(d)
    c,y,R,A,L = inputs(d)
    i,u,v = pair(d,-1,c,y,R,A,L)
    assert len(i)==3650
    h = d.daily
    floor = c.shift().rolling(60).min()
    prior = logbp(c.shift(),floor).to_numpy()
    short = np.abs(prior[i,u]-prior[i,v])<=50
    touch = -np.log(h["low"].astype(float)/floor).to_numpy()[i,v]>=-1e-7
    assert touch.sum()==2019
    g,p = segments(d)
    prev = logbp(c.shift(6),c.shift()).to_numpy()
    masks = [("touch",touch),("untouched",~touch),("closeprior",short)]
    ok = paths(d,i,u,v,-1,parts=(g,p),groups=masks,info=[("prior drop",prev),("distance",prior)])
    print("prior gap diff in slice",np.mean((prior[i,u]-prior[i,v])[short]),
          "T drop diff",np.mean((-1e4*y.to_numpy()[i,u]+1e4*y.to_numpy()[i,v])[short]))
    sec = h["industry"].to_numpy()
    print("same sector",np.sum(sec[i,u]==sec[i,v]))
    for nm,z in [("gap",g),("post",p)]:
        adj = -residual(z,sec)
        a,b = adj[i,u],adj[i,v]
        keep = report(d,i,u,v,a,b,"industry "+nm,annual=nm=="post")
        print("raw same sample",np.mean((z[i,v]-z[i,u])[keep]))
        if nm=="post":
            for title,m in masks:
                report(d,i[m],u[m],v[m],a[m],b[m],title+" net",annual=False,detail=False)


if __name__=="__main__":
    run(load(industry=True))
