"""E007. 三天同向对比同日、同累计、相似最后一天的混合路径。"""
import numpy as np
from exploration.data import load
from .paired import paired,panel,shape
from .e004_01 import choose


def compute(d):
    close,pre,hi,lo = [d.daily[k].astype(float) for k in ("close","preclose","high","low")]
    r = np.log(close/pre)
    r = r.mask(r.abs()<1e-7,0)
    path = r.rolling(3).sum()
    normal = np.log(hi/lo).shift(3).rolling(20).mean()
    return r,path,normal


def future(d):
    o,p,c = [d.after(k,1).to_numpy(float) for k in ("open","preclose","close")]
    return {"full":np.log(c/p),"gap":np.log(o/p),"session":np.log(c/o)}


def run(d):
    panel(d)
    r,path,normal = compute(d)
    ends = (np.arange(len(r))-22)%4==0
    fs = [(path.to_numpy(),.006),(r.to_numpy(),.004),(np.log(normal.to_numpy()),.2)]
    later = future(d)
    for sign in (1,-1):
        x,y,z = r*sign,r.shift()*sign,r.shift(2)*sign
        ready = (normal>0)&(x>0)&(y+z>0)
        ready.loc[~ends] = False
        a,b = ready&(y>0)&(z>0),ready&(y*z<0)
        print("sign",sign,"continuous",shape(a),"mixed",shape(b))
        i,u,v = choose(a.to_numpy(),b.to_numpy(),fs)
        print("matched",len(i),r.columns[u].nunique(),r.columns[v].nunique(),r.index[i].nunique(),
              "last",int((i==len(r)-1).sum()))
        print("means",[(float(f[i,u].mean()),float(f[i,v].mean())) for f,_ in fs])
        for key,h in later.items():
            obs = np.where(np.isfinite(h),(sign*h>=1e-7).astype(float),np.nan)
            l,g = obs[i,u],obs[i,v]
            ok = np.isfinite(l)&np.isfinite(g)
            print("own",np.isfinite(l).sum(),np.isfinite(g).sum(),100*np.nanmean(l),
                  100*np.nanmean(g),"paired ctrl stocks",r.columns[v[ok]].nunique())
            paired(r.index[i],r.columns[u],l,g,key)


if __name__=="__main__":
    run(load())
