"""E056。月末同业前期相对强弱差及次开后回吐，与月内同星期比较。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e008_01 import dates
from .e046_01 import count
from .e050_01 import losses
from .daily_pairs import match,balance
from .event_paths import logbp,segments,report,delete,fmt


def calendar(d):
    t = d.eligible.index
    day = np.array([[t.get_loc(a),t.get_loc(b)] for a,b in dates(t)],int)
    assert len(np.unique(day))==day.size and (day[:,0]>day[:,1]).all()
    print("calendar",len(day),int(np.sum((t[day[:,0]]-t[day[:,1]]).days==7)))
    return day


def setup(d,day):
    h = d.daily
    cl,op,raw,v = (h[k].astype(float) for k in ("close","open","raw_close","amount"))
    amp = logbp(h["high"],h["low"])
    def log(z):
        return np.log(z.where(z>0)).to_numpy()
    history = (cl.shift().rolling(21).count()>=21).to_numpy()
    path = logbp(cl.shift(),cl.shift(21)).to_numpy()
    sector = h["industry"].shift().to_numpy()
    relative = np.full(path.shape,np.nan)
    for t in day.ravel():
        code,names = pd.factorize(sector[t])
        ok = history[t]&(code>=0)&np.isfinite(path[t])
        s = code[ok]
        n = np.bincount(s,minlength=len(names))
        total = np.bincount(s,weights=path[t,ok],minlength=len(names))
        a = path[t,ok]
        relative[t,ok] = np.where(n[s]>=6,a-(total[s]-a)/np.maximum(n[s]-1,1),np.nan)
    z = {"past":path,"relative":relative,"absdev":abs(relative),"size":log(h["float_mv"].astype(float).shift()),
         "hist":log(amp.shift().rolling(20).mean()),"price":log(raw.shift()),
         "prior":logbp(cl.shift(),cl.shift(2)).to_numpy(),"last5":logbp(cl.shift(),cl.shift(6)).to_numpy(),
         "cash":log(v.shift().rolling(20).median()),"gapT":logbp(op,cl.shift()).to_numpy(),
         "dayT":logbp(cl,op).to_numpy(),"net":logbp(cl,cl.shift()).to_numpy(),
         "ampT":amp.to_numpy(),"amount":log(v/v.shift().rolling(20).median())}
    fs = [(z[k],w) for k,w in (("absdev",500),("size",1.1),("hist",.45))]
    ready = np.isfinite(sum(x for x,_ in fs))
    stable = ready&d.eligible.to_numpy()&pd.notna(sector)&(sector==h["industry"].to_numpy())
    a,b = stable&(relative>=500),stable&(relative<=-500)
    for name,ix in zip(("end","prev"),day.T):
        print("poolside",name,*[count(z0[ix]) for z0 in (ready,stable,a,b)])
    return a,b,fs,sector,z


def observe(d,label,idx,z,g,p):
    i,u,v = idx
    print("arm",label,len(i))
    assert len(i) and (z["relative"][i,u]>=500).all() and (z["relative"][i,v]<=-500).all()
    balance(i,u,v,[(k,z[k]) for k in ("absdev","size","hist","price","cash")])
    for key,f in z.items():
        report(d,i,u,v,f[i,u],f[i,v],label+key,detail=key in ("net","dayT"),
               annual=key in ("past","prior","last5","gapT","dayT","net","amount"))
    common = np.isfinite(g[i,u]+g[i,v]+p[i,u]+p[i,v])
    for key,f in (("gap",g),("post",p)):
        seen = report(d,i,u,v,f[i,u],f[i,v],label+key)
        assert np.array_equal(common,seen)
        losses(i,u,v,np.ones(len(i),bool),f,label+key)
    for tag,m in (("seen",common),("gone",~common&(i<len(p)-1))):
        if m.any():
            for k in ("net","ampT","relative","amount"):
                f = z[k]
                report(d,i[m],u[m],v[m],f[i[m],u[m]],f[i[m],v[m]],label+tag+k,detail=False,annual=False)
    fields = {}
    for k,f in [(s,z[s]) for s in ("past","prior","last5","gapT","dayT","net","amount")]+[
                ("gap",g),("post",p),("seen",z["net"])]:
        x = f[i,u]-f[i,v]
        m = common if k=="seen" else np.isfinite(x)
        n = np.bincount(i[m],minlength=len(f))
        total = np.bincount(i[m],weights=x[m],minlength=len(f))
        fields[k] = (n,np.where(n>0,total/np.maximum(n,1),np.nan))
    return fields


def compare(d,day,left,right):
    t = d.eligible.index
    e,c = day.T
    sep = np.isin(t[e].month,[5,11])
    quarter = t[e].month%3==0
    for k,(n,a) in left.items():
        m,b = right[k]
        x,y = a[e],b[c]
        present = np.isfinite(x+y)
        def show(name,mask):
            u = mask&present
            w = x[u]-y[u]
            if len(w):
                print("cmp",k,name,len(w),n[e[u]].sum(),m[c[u]].sum(),
                      fmt(x[u].mean(),y[u].mean(),w.mean(),np.median(w),100*(w>0).mean()))
        show("all",present)
        if k in ("net","dayT","gap","post","seen","amount"):
            for name,mask in (("maynov",sep),("other",~sep),("quarter",quarter),("ordinary",~quarter)):
                show(name,mask)
            for yr in np.unique(t[e].year):
                show(str(yr),t[e].year==yr)
        if present.sum()>1:
            w = x[present]-y[present]
            print("jack",k,fmt(*delete(w,t[e[present]].values),*delete(w,t[e[present]].year)))
        if k in ("net","gap","post","seen"):
            for pos in np.flatnonzero(present):
                print("dt",k,str(t[e[pos]].date()),str(t[c[pos]].date()),int(n[e[pos]]),int(m[c[pos]]),
                      fmt(x[pos],y[pos]))


def run(d):
    panel(d)
    day = calendar(d)
    a,b,fs,sector,z = setup(d,day)
    idx = match(a,b,fs,1,equal=sector)
    g,p = segments(d)
    rows = []
    for label,ix in zip(("end","prev"),day.T):
        mask = np.isin(idx[0],ix)
        rows.append(observe(d,label,idx[:,mask],z,g,p))
    compare(d,day,*rows)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
