"""E059 深入 1。按对与按日分开，并在三元组外测量共同市场及行业变动。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import segments,report,delete,fmt
from .e059_01 import data,triads


def stable_codes(d):
    x = d.daily["industry"].to_numpy()
    return np.where(d.eligible.to_numpy(),pd.factorize(x.ravel())[0].reshape(x.shape),-1)


def aggregate(field,sec):
    size = int(sec.max()+1)
    take = (sec>=0)&np.isfinite(field)
    sums = np.zeros((len(field),size))
    cnt = np.zeros_like(sums)
    rows,cols = np.where(take)
    np.add.at(sums,(rows,sec[take]),field[take])
    np.add.at(cnt,(rows,sec[take]),1)
    return sums,cnt


def exposure(sec,idx,field,z):
    i,a,u,v = idx
    past = i[:,None]+np.arange(-60,0)
    tag = sec[i,a]
    stable = np.logical_and.reduce([np.all(sec[past,j[:,None]]==tag[:,None],axis=1) for j in (a,u,v)])
    def reference(field,dates,members):
        sums,cnt = aggregate(field,sec)
        j = tag[:,None]
        sx = sums[dates,j]
        n = cnt[dates,j]
        m = cnt.sum(axis=1)[dates]-n
        mv = sums.sum(axis=1)[dates]-sx
        for k in (a,u,v):
            value = field[dates,k[:,None]]
            keep = np.isfinite(value)&(sec[dates,k[:,None]]==j)
            n = n-keep
            sx = sx-np.where(keep,value,0.)
        ok = (n>=5)&(m>=150)
        if members is not None:
            sn = members[dates,j]
            ok &= (n>=.8*(sn-3))&(m>=.8*(members.sum(axis=1)[dates]-sn))
        market = np.where(ok,mv/np.maximum(m,1),np.nan)
        return market,np.where(ok,sx/np.maximum(n,1),np.nan)-market
    x,y = reference(field,past,None)
    _,members = aggregate(np.ones_like(field),sec)
    obsM,obsI = (v0.ravel() for v0 in reference(z,i[:,None],members))
    def center(w):
        return w-w.mean(axis=1)[:,None]
    def dot(s,t):
        return (s*t).sum(axis=1)
    m,r = center(x),center(y)
    aa,bb,ab = dot(m,m),dot(r,r),dot(m,r)
    det = aa*bb-ab*ab
    fit = stable&(det>1e-10*aa*bb)&(det>0)
    det = np.where(fit,det,np.nan)
    def coef(j):
        f = field[past,j[:,None]]
        p,q = dot(m,center(f)),dot(r,center(f))
        beta = (bb*p-ab*q)/det
        gamma = (aa*q-ab*p)/det
        alpha = f.mean(axis=1)-beta*x.mean(axis=1)-gamma*y.mean(axis=1)
        return beta,gamma,alpha
    b,g,k = [np.stack(pair,axis=1) for pair in zip(coef(u),coef(v))]
    ok = fit&np.isfinite(b.sum(axis=1)+g.sum(axis=1)+k.sum(axis=1))
    ref = np.isfinite(obsM+obsI)
    return (stable,ok,ref),(b,g,k,b*obsM[:,None],g*obsI[:,None])


def calendar(d,i,x,y,label):
    use = np.isfinite(x+y)
    if not use.any():
        return
    group = i[use]
    days,rev,n = np.unique(group,return_inverse=True,return_counts=True)
    years = d.eligible.index[days].year.to_numpy()
    a,b = [np.bincount(rev,weights=u[use])/n for u in (x,y)]
    def line(yr,s):
        w = n[s]
        z = (a-b)[s]
        print("date",label,yr,n[s].sum(),s.sum(),fmt(a[s].mean(),b[s].mean(),z.mean(),np.average(z,weights=w)))
    line(0,np.ones(len(days),bool))
    for year in np.unique(years):
        line(year,years==year)
    if len(days)>=2:
        z = a-b
        print("diag",label,(z>0).sum(),fmt(*delete(z,days),*delete(z,d.eligible.index[days].to_period("M").asi8)))


def run(d):
    panel(d)
    f = data(d)
    idx,_,_ = triads(d,f)
    i,a,u,v = idx
    assert len(i)==17128
    q = np.sign(f["net"][i,a]-f["net"][i,u])
    sec = stable_codes(d)
    g,p = segments(d)
    seen = np.isfinite(g[i,u]+p[i,u]+g[i,v]+p[i,v])
    assert seen.sum()==16935 and abs(np.nanmean(q*(p[i,u]-p[i,v]))-3.414)<.001
    n = np.bincount(i)[i]
    sparse = n<10
    print("density",sparse.sum(),(~sparse).sum(),(sparse&seen).sum(),(~sparse&seen).sum())
    for name,z,field in (("g",g,f["Tgap"]),("p",p,f["Tday"])):
        (stable,ok,ref),(beta,gamma,alpha,mkt,ind) = exposure(sec,idx,field,z)
        joint = seen&ok&ref
        print("cover",name,*[flag.sum() for flag in (stable,ok,ref,seen,seen&ok,joint,joint&sparse,joint&~sparse)])
        raw = np.stack((z[i,u],z[i,v]),axis=1)
        left = raw-mkt-ind
        def show(key,mat,mask,adjust=True,detail=False,day=False):
            label = name+key
            if adjust:
                mat = mat*q[:,None]
            x,y = mat[mask].T
            if len(x):
                report(d,i[mask],u[mask],v[mask],x,y,label,annual=detail,detail=detail)
                if day:
                    calendar(d,i[mask],x,y,label)
        show("base",raw,seen,True,True,True)
        for tag,bucket in (("few",sparse),("many",~sparse)):
            show(tag,raw,seen&bucket,True,True,True)
        show("beta",beta,joint,False)
        show("gamma",gamma,joint,False)
        for key,mat in (("raw",raw),("mkt",mkt),("ind",ind),("alpha",alpha),
                        ("left",left),("demean",left-alpha)):
            show(key,mat,joint,True,True,True)
        for tag,mask in (("up",q>0),("down",q<0),("few",sparse),("many",~sparse)):
            show(tag+"Raw",raw,joint&mask,True,True)
            show(tag+"Net",left,joint&mask,True,True,True)
        show("excluded",raw,seen&~joint,True,True)
        if name=="p":
            for fld in ("old","past","net","price","hist","relative"):
                z0 = f[fld]
                show("pre"+fld,np.stack((z0[i,u],z0[i,v]),axis=1),joint,fld in ("old","past","net"))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
