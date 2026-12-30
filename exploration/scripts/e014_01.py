"""E014. 价格以外的行业同步，检验十五分钟内的局部成交集中。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired
from .e012_01 import slices
from .e003_01 import match


def triples(d,ix):
    h = d.daily
    size = h["float_mv"].iloc[ix-1].to_numpy(float)
    sectors = h["industry"].iloc[ix].to_numpy()
    codes = d.eligible.columns
    prefix = codes.str.extract(r"(\d{6})",expand=False).str[:3].to_numpy()
    ready = np.isfinite(size)&(size>0)&pd.notna(sectors)&d.eligible.iloc[ix].values
    j = np.flatnonzero(ready)
    return j[match(sectors[j],prefix[j],np.log(size[j]),.02)]


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    rows,missing = [],[]
    n = count = bad = 0
    for i in range(1,len(days),5):
        t = days[i]
        try:
            p,_ = slices(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        n += int((p>=.55).sum())
        a,b,c = triples(d,i)
        k,j = np.where(p[:,a]>=.55)
        count += len(k)
        u,v,w = a[j],b[j],c[j]
        x,y = p[k,v],p[k,w]
        prior = k%6!=0
        following = k%6!=5
        # 边界用零权重，仅内部窗口比较两邻。
        z = pd.DataFrame({"t":t,"s":codes[u],"b":codes[v],"c":codes[w],
                         "x":x,"y":y,"k":k,"sect":d.daily["industry"].iloc[i,u].to_numpy()})
        left,right = np.maximum(0,k-1),np.minimum(11,k+1)
        for tag,pos in (("x",v),("y",w)):
            z[tag+"l"] = np.where(prior,p[left,pos],np.nan)
            z[tag+"r"] = np.where(following,p[right,pos],np.nan)
        rows.append(z)
        if i==1 or (i-1)%400==0:
            print(i,t.date(),n,count,flush=True)
    f = pd.concat(rows,ignore_index=True)
    print("missing",missing,"all events,matched",n,count,"t/s",f.t.nunique(),f.s.nunique())
    print("separate",f.x.count(),f.y.count(),f.x.mean(),f.y.mean(),
          (f.x.dropna()>=.55).mean(),(f.y.dropna()>=.55).mean())
    g = f.dropna(subset=["x","y"])
    print("joint",len(g),g.s.nunique(),g.b.nunique(),g.c.nunique(),g.t.nunique())
    for key,fn in (("local",lambda v:v), ("peak",lambda v:(v>=.55).astype(float))):
        x,y = fn(g.x),fn(g.y)
        paired(g.t,g.s,x,y,key)
        sec = (x-y).groupby(g.sect).agg(["sum","size","mean"])
        leave = ((x-y).sum()-sec["sum"])/(len(g)-sec["size"])
        print("sectors pos/n",sum(sec["mean"]>0),len(sec),"loo",100*leave.min(),100*leave.max())
        q = g.dropna()
        print("interior required",((g.k%6>0)&(g.k%6<5)).sum(),"usable",len(q),q.s.nunique(),q.t.nunique())
        oe = (fn(q.xl)+fn(q.xr))/2
        ob = (fn(q.yl)+fn(q.yr))/2
        print("interior focal and neighbor means",*[100*v.mean() for v in (fn(q.x),fn(q.y),oe,ob)])
        paired(q.t,q.s,fn(q.x)-fn(q.y),oe-ob,key+" diff versus adjacent",annual=False)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
