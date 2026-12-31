"""E038 深入 1。交换观察股，分离冲击之后同段市场变化。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count
from .e038_01 import context,pairs,check
from .event_paths import fmt


def data(d):
    panel(d)
    ctx = context(d,1)
    days = range(21,len(d.eligible),3)
    frames,missing = [],[]
    tally = np.zeros(9,np.int64)
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("count",))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        ff = pairs(d,k,ids,m,ctx,tally)
        if ff:
            p,prec = cents(m["close"])
            pos = valid_count(m["volume"],m["amount"],m["count"])[0]&prec
            for f in ff:
                j = int(f.j.iloc[0])
                s = np.sign(f.shock.iloc[0])
                ok = ctx[0][ids]&pos[j-1:j+6].all(axis=0)
                assert ok.sum()<=f.nref.iloc[0]
                f["live"] = ok.sum()
                for key,a,b in (("next",0,1),("rest",1,5),("follow",0,5)):
                    move = 10000*s*np.log(p[j+b,ok]/p[j+a,ok])
                    f["m_"+key] = move.mean() if len(move)>=250 else np.nan
                frames.append(f)
        if t%80==0:
            print("read",t,len(days),tally.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("tally",tally.tolist())
    if not frames:
        return None
    f = pd.concat(frames,ignore_index=True)
    assert not f.duplicated(["k","j","u"]).any() and not f.duplicated(["k","j","v"]).any()
    assert np.nanmax(abs(f.m_next+f.m_rest-f.m_follow))<1e-7
    print("coverage",f.k.nunique(),(300*f.k+f.j).nunique(),f.industry.nunique(),
          fmt(f.shock.abs().mean(),f.breadth.mean(),f.nref.mean(),f.live.mean()))
    return f


def slope(x,z):
    xc = x-x.mean()
    den = xc@xc
    if den<=0:
        return np.full(2,np.nan)
    b = (xc@z)/den
    return np.array([z.mean()-x.mean()*b,b])


def describe(d,f,key,lim):
    x = f["m_"+key].to_numpy()
    z = (f["a_"+key]-f["b_"+key]).to_numpy()
    assert np.isfinite(x).all() and np.isfinite(z).all()
    m = d.eligible.index[f.k.to_numpy()].to_period("M").asi8
    coefs = np.array([slope(x[m!=v],z[m!=v]) for v in np.unique(m)]) if len(np.unique(m))>=2 else np.full((1,2),np.nan)
    print("fit",key,len(f),fmt(x.mean(),*slope(x,z),*coefs.min(axis=0),*coefs.max(axis=0)))
    for label,ok in (("reverse",x < -lim),("quiet",abs(x)<=lim),("extend",x>lim)):
        if ok.any():
            print("path",label,key,ok.sum(),(f.k[ok]*300+f.j[ok]).nunique(),fmt(x[ok].mean()))
            check(d,f[ok],key,label+" "+key,detail=label=="quiet")


def run(d):
    f = data(d)
    if f is None:
        return
    for key in ("n","p","A","prior","pre1","same","empty"):
        check(d,f,key,annual=False,detail=False)
    for key in ("hit","next","rest","follow","net"):
        check(d,f,key)
    both = f.a_complete&f.b_complete
    g = f[both&f.m_follow.notna()]
    print("common",both.sum(),f.m_follow.notna().sum(),len(g),(300*g.k+g.j).nunique())
    if len(g):
        for key in ("hit","next","rest","follow"):
            check(d,g,key,"full "+key,detail=False)
        for key,lim in (("next",2.),("rest",4.)):
            describe(d,g,key,lim)
        for grp,mask in (("up",g.shock>0),("down",g.shock<0)):
            for key in ("next","rest","follow"):
                check(d,g[mask],key,grp+" "+key,detail=False,annual=False)


if __name__=="__main__":
    run(load(industry=True))
