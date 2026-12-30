"""E016 深入 2. 原始放量样本，按 T 日涨跌方向拆分 T+1 价格变化。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e016_01 import pairs
from .e020_02 import residual
from .event_paths import paths,segments,logbp,report


def run(d):
    panel(d)
    i,u,v,B = pairs(d)
    assert len(i)==785
    h = d.daily
    r = logbp(h["close"],h["preclose"]).to_numpy()
    sign = np.sign(r[i,u])
    assert np.array_equal(sign,np.sign(r[i,v]))
    prev = logbp(h["close"].shift(),h["close"].shift(6)).to_numpy()
    active = np.log(h["amount"].astype(float).shift().rolling(5).median().to_numpy()/B)
    balanced = abs(active[i,u]-active[i,v])<=.20
    g,p = segments(d)
    complete = paths(d,i,u,v,sign,parts=(g,p),
                     groups=[("up",sign>0),("down",sign<0),("prevol",balanced)],
                     info=[("prelog",100*active)])
    for name,z in (("prior5",prev),("T",r)):
        report(d,i,u,v,sign*z[i,u],sign*z[i,v],name,detail=False,annual=False)
    sec = h["industry"].to_numpy()
    print("same industry",np.sum(sec[i,u]==sec[i,v]))
    for nm,z in (("gap",g),("post",p)):
        adj = residual(z,sec)
        x,y = sign*adj[i,u],sign*adj[i,v]
        ok = report(d,i,u,v,x,y,"sector "+nm,annual=(nm=="post"))
        if ok.any():
            print("raw same sample",(sign*(z[i,u]-z[i,v]))[ok].mean())
    print("prior5 complete mean",np.mean((sign*(prev[i,u]-prev[i,v]))[complete]))


if __name__=="__main__":
    run(load(industry=True))
