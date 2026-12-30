"""E020. 原配对前后相同距离，扣除当日其余同行振幅。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e020_01 import make_pairs


def residual(z,sector):
    y = np.full(z.shape,np.nan)
    for k,r in enumerate(z):
        ids,g = pd.factorize(sector[k])
        ok = (ids>=0)&np.isfinite(r)
        j = ids[ok]
        m = np.bincount(j,minlength=len(g))[j]-1
        group = np.bincount(j,weights=r[ok],minlength=len(g))[j]-r[ok]
        y[k,ok] = np.where(m>=5,r[ok]-group/np.maximum(m,1),np.nan)
    return y


def run(d):
    panel(d)
    t,s = d.eligible.axes
    i,u,v,R,A = make_pairs(d)
    z = R.to_numpy()*10000
    group = d.daily["industry"].to_numpy()
    print("same sector",np.sum(group[i,u]==group[i,v]))
    resid = residual(z,group)
    for h in (1,5):
        j = np.minimum(i+h,len(t)-1)
        ok = (i+h<len(t)) & np.isfinite(resid[j,u]+resid[j,v]+resid[i-h,u]+resid[i-h,v])
        a,b,c = i[ok],u[ok],v[ok]
        print("h",h,"n",len(a),s[b].nunique(),s[c].nunique(),t[a].nunique(),"missing",len(i)-len(a))
        for label,q in [("raw",z),("residual",resid)]:
            x,y = q[a-h,b],q[a-h,c]
            f,g = q[a+h,b],q[a+h,c]
            for name,l,r in [("pre",x,y),("post",f,g)]:
                print(label,name,l.mean(),r.mean(),(l-r).mean(),np.round(pd.Series(l-r).groupby(t[a].year).mean().to_numpy(),2))
            paired(t[a],s[b],f-x,g-y,label+" change",scale=1)


if __name__=="__main__":
    run(load(industry=True))
