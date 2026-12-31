"""E062 深入 1。普通单缺口对连续股票，固定行业与窗口前的波动和活动。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import report,fmt,delete
from .daily_pairs import match
from .e046_01 import count
from .e062_01 import masks,values,history


def sample(d,w,z):
    m = masks(d,w)
    sec = d.daily["industry"].to_numpy()
    def before(x):
        return pd.DataFrame(x).rolling(20).mean().shift(w+1).to_numpy()
    pre = {k:before(x) for k,x in z.items() if k in ("amp","body","rate")}
    def lag(x):
        return pd.DataFrame(x).shift(w+1).to_numpy()
    pre["size"] = lag(z["size"])
    pre["price"] = lag(np.log(d.daily["raw_close"].astype(float)))
    def logged(f):
        return np.log(np.where(f>0,f,np.nan))
    fs = [(logged(pre["amp"]),.30),(logged(pre["rate"]),.65),(pre["size"],.65),(pre["price"],.65)]
    ok = np.isfinite(sum(x for x,w0 in fs))&pd.notna(sec)&np.isfinite(sum(z.values()))
    e,b = m["other"]&ok,m["keep"]&ok
    print("ready",w,count(e),count(b))
    idx = match(e,b,fs,0,equal=sec)
    i,u,v = idx
    print("matched",w,len(i),len(np.unique(u)),len(np.unique(v)),len(np.unique(i)))
    assert np.all(sec[i,u]==sec[i,v])
    for j,(x,width) in enumerate(fs):
        delta = abs(x[i,u]-x[i,v])
        assert (delta<=width+1e-8).all()
        print("mad",w,j,fmt(delta.mean()))
    present = d.eligible.to_numpy(bool)
    src = history(np.arange(len(present))[:,None]*(~present),w)[i,u]
    age = i-src
    assert ((age<=w)&(age>0)).all()
    assert (present[src-1,u]&present[src+1,u]).all()
    assert not present[src,u].any()
    return idx,src,pre


def run(d):
    panel(d)
    z = values(d)
    for w in (20,60):
        (i,u,v),src,pre = sample(d,w,z)
        age = i-src
        tag = "w"+str(w)
        key = src*len(d.eligible.columns)+u
        n,first,cnt = np.unique(key,return_index=True,return_counts=True)
        once = np.zeros(len(i),bool)
        once[first] = True
        print("sources",tag,len(n),cnt.max(),len(np.unique(src)))
        phases = [("allp",age>0),("recent",age<=5),("middle",(age>5)&(age<=w-5)),
                  ("early",age>w-5),("first",once)]
        def show(label,arr,mask,detail):
            x,y = arr[i[mask],u[mask]],arr[i[mask],v[mask]]
            report(d,i[mask],u[mask],v[mask],x,y,tag+label,annual=detail,detail=detail)
        for nm,mask in phases:
            print("group",tag,nm,mask.sum(),len(np.unique(key[mask])),len(np.unique(src[mask])))
            if not mask.any():
                continue
            for name in ("amp","rate","body"):
                long = nm in ("allp","first")
                if name=="body" and not long:
                    continue
                show(nm+"Past"+name,pre[name],mask,False)
                show(nm+"Now"+name,z[name],mask,long or name=="amp")
                show(nm+"Change"+name,z[name]-pre[name],mask,True)
                if nm=="allp":
                    a = z[name]-pre[name]
                    dif = a[i,u]-a[i,v]
                    print("cluster",tag,name,fmt(*delete(dif,src),*delete(dif,key)))
            if nm=="allp":
                for fld in ("size","price"):
                    show("Past"+fld,pre[fld],mask,False)
                show("Nowsize",z["size"],mask,False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
