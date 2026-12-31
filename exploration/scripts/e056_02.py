"""E056 深入 1。月内较早同星期锁定强弱股票对，沿用到最后工作日。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e056_01 import calendar,setup,compare
from .daily_pairs import match
from .event_paths import segments,report
from .e050_01 import losses


def run(d):
    panel(d)
    day = calendar(d)
    a,b,fs,sector,z = setup(d,day)
    idx = match(a,b,fs,1,equal=sector)
    j,u,v = idx[:,np.isin(idx[0],day[:,1])]
    assert len(j)==3771 and (a[j,u]&b[j,v]).all()
    times = dict((m,t) for t,m in day)
    i = np.array([times[t] for t in j])
    assert (i>j).all()
    print("initial",len(i),len(np.unique(i)),len(np.unique(u)),len(np.unique(v)))
    distance,cnt = np.unique(i-j,return_counts=True)
    for h,n in zip(distance,cnt):
        print("distance",h,n,len(np.unique(i[i-j==h])))
    g,p = segments(d)
    prior = z["net"]
    flags = np.isfinite(prior[i,u]+prior[i,v])
    can = np.isfinite(z["relative"][i,u]+z["relative"][i,v])&flags
    both = flags&a[i,u]&b[i,v]&(sector[i,u]==sector[i,v])
    mixed = flags&np.isfinite(z["past"][i,u]+z["past"][i,v])
    sec = d.daily["industry"].to_numpy()
    peer = flags&pd.notna(sec[i,u])&pd.notna(sec[i,v])&(sec[i,u]==sec[i,v])
    print("status",flags.sum(),can.sum(),both.sum(),mixed.sum(),
          (mixed&(z["past"][i,u]>z["past"][i,v])).sum(),peer.sum())
    final = flags&np.isfinite(g[i,u]+g[i,v]+p[i,u]+p[i,v])
    earlier = np.isfinite(g[j,u]+g[j,v]+p[j,u]+p[j,v])
    print("usable",final.sum(),earlier.sum(),(earlier&final).sum(),
          (final&~earlier).sum(),(earlier&~final).sum(),(~final&~earlier).sum())
    print("lossEnd",len(i),np.sum(~np.isfinite(prior[i,u])&np.isfinite(prior[i,v])),
          np.sum(np.isfinite(prior[i,u])&~np.isfinite(prior[i,v])),
          np.sum(~np.isfinite(prior[i,u])&~np.isfinite(prior[i,v])))
    for name,x in (("gap",g),("post",p)):
        losses(i,u,v,flags,x,name)
        report(d,i[flags],u[flags],v[flags],x[i[flags],u[flags]],x[i[flags],v[flags]],"own"+name)
    for name,mask in (("kept",flags),("gone",~flags),("common",earlier&final),
                      ("missing",~(earlier&final)&(i+1<len(p)))):
        if not mask.any():
            continue
        for k in ("past","net","amount","hist"):
            f = z[k]
            report(d,i[mask],u[mask],v[mask],f[j[mask],u[mask]],f[j[mask],v[mask]],
                   name+k,detail=False,annual=False)
    left,right = {},{}
    for k,f in [(s,z[s]) for s in ("past","prior","last5","gapT","dayT","net","amount")]+[
                 ("gap",g),("post",p),("seen",prior)]:
        mask = (final&earlier) if k in ("gap","post","seen") else flags
        ok = mask&np.isfinite(f[i,u]+f[i,v]+f[j,u]+f[j,v])
        e,c,h,l = i[ok],j[ok],u[ok],v[ok]
        x,y = f[e,h]-f[e,l],f[c,h]-f[c,l]
        for t,diff,out in ((e,x,left),(c,y,right)):
            n = np.bincount(t,minlength=len(f))
            total = np.bincount(t,weights=diff,minlength=len(f))
            out[k] = n,np.where(n>0,total/np.maximum(n,1),np.nan)
        report(d,e,h,l,x,y,"fixed"+k,detail=k in ("net","gap","post","amount"))
        if k in ("gap","post","net"):
            for t,nm in ((e,"late"),(c,"early")):
                report(d,e,h,l,f[t,h],f[t,l],nm+k,detail=False,annual=False)
    compare(d,day,left,right)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
