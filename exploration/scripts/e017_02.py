"""E017 深入 1. 前一日与次日，使用错开日期及共同样本。"""
import numpy as np
from exploration.data import load
from .e017_01 import match
from .paired import panel,paired


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    i,a,b,R,A,L,sector = match(d,offset=1)
    keep = (i-21)%4==0
    i,a,b = i[keep],a[keep],b[keep]
    print("selected",len(i),codes[a].nunique(),codes[b].nunique(),days[i].nunique(),
          "clusters",len(set(zip(i,sector[i,a]))),"last",sum(i==len(days)-1))
    for label,z,mult in (("R",R,10000),("amount",L,100)):
        x,y = (z.shift(-1).to_numpy()[i,j]*mult for j in (a,b))
        u,v = (z.shift(1).to_numpy()[i,j]*mult for j in (a,b))
        for key,h,k in (("before",u,v),("after",x,y)):
            ok = np.isfinite(h)&np.isfinite(k)
            print(label,key,"own",np.isfinite(h).sum(),np.isfinite(k).sum(),np.nanmean(h),np.nanmean(k),
                  "both",ok.sum(),h[ok].mean(),k[ok].mean())
        ok = np.isfinite(x+y+u+v)
        print("joint ctrl stocks",codes[b[ok]].nunique(),"clusters",len(set(zip(i[ok],sector[i[ok],a[ok]]))))
        for g,h in ((u,v),(x,y)):
            print("joint",g[ok].mean(),h[ok].mean(),(g-h)[ok].mean())
        paired(days[i[ok]],codes[a[ok]],(x-u)[ok],(y-v)[ok],label+" diff",scale=1)


if __name__=="__main__":
    run(load(industry=True))
