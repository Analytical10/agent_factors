"""E039 深入 2。把跳变两侧用于筛选的成交价移出净变化的起止点。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count
from .e039_01 import clocks
from .e039_02 import compare,crossdates
from .event_paths import report,fmt


def outside(m,j,x):
    idx = (j,x)
    (c,pc),(o,po),(h,ph),(l,pl) = [cents(m[key][idx]) for key in ("close","open","high","low")]
    v,a,n = (m[name][idx] for name in ("volume","amount","count"))
    pos,_ = valid_count(v,a,n)
    ok = pos&pc&po&ph&pl&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))&((n>1)|(l==h))
    w = np.divide(a*100,v,out=np.full_like(a,np.nan),where=ok)
    wok = ok&(v==np.rint(v))&(w>=l-.02)&(w<=h+.02)
    return np.where(ok,c,np.nan),np.where(wok,w,np.nan)


def observe(m,ids,k,yr):
    ok,left,o,c,r,dist,single,bad = clocks(m)
    y,x = np.nonzero(ok&(abs(r)>=20)&(abs(dist)>=2))
    if not len(x):
        return None
    j = np.array([121,31,91,181])[y]
    s = np.sign(r[y,x])
    base = left[y,x]
    start,w0 = outside(m,j-2,x)
    stop,w1 = outside(m,j+1,x)
    idx = j[:,None]+np.arange(1,5)
    closes,_ = outside(m,idx,x[:,None])
    fifth = np.where(np.isfinite(closes).all(axis=1),closes[:,-1],np.nan)
    def move(a,b):
        return 10000*s*np.log(b/a)
    jump = s*r[y,x]
    pre,post = move(start,base),move(o[y,x],stop)
    net = move(start,stop)
    late = move(start,fifth)
    wnet = move(w0,w1)
    assert np.allclose(net,pre+jump+post,equal_nan=True)
    assert np.allclose(late,pre+move(base,fifth),equal_nan=True)
    return pd.DataFrame({"k":k,"yr":yr,"j":j,"u":ids[x],"s":s,"jump":jump,
        "p":base/100,"n":m["count"][j-1,x],"cnt":m["count"][j,x],
        "before":pre,"after":post,"oneEnd":move(base,stop),"fifth":move(base,fifth),
        "outer":net,"wouter":wnet,"late":late,"change":net-jump,
        "positive":np.where(np.isfinite(net),100.*(net>0),np.nan),
        "retain":np.where(np.isfinite(net),100.*(net>=.5*jump),np.nan)})


def run(d):
    panel(d)
    days = range(20,len(d.eligible),2)
    t = d.eligible.index
    print("calendar 2022-12-06",t.get_loc(pd.Timestamp("2022-12-06")),
          t.get_loc(pd.Timestamp("2022-12-06")) in range(21,len(t),2))
    frames,missing = [],[]
    for z,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(t[k].date()))
            continue
        q = observe(m,ids,k,t[k].year)
        if q is not None:
            frames.append(q)
        if z%120==0:
            print("read",z,len(days),len(frames),flush=True)
    print("days,missing",len(days),missing)
    if not frames:
        return
    f = pd.concat(frames,ignore_index=True)
    assert not f.duplicated(["k","u","j"]).any()
    for mark,flag in (("noon",f.j==121),("regular",f.j!=121)):
        a = f[flag]
        print("eligible",mark,len(a),a.u.nunique(),a.k.nunique())
        for key in ("jump","before","oneEnd","outer","wouter","late","retain"):
            print("level",mark,key,a[key].count(),fmt(a[key].mean(),a[key].median()))
    u,v = compare(f)
    print("matched",len(u))
    if not len(u):
        return
    a,b = [f.iloc[z].reset_index(drop=True) for z in (u,v)]
    assert (a.u==b.u).all() and (a.k>b.k).all() and (a.yr==b.yr).all()
    assert (a.s==b.s).all() and (a.j==121).all() and (b.j!=121).all()
    assert len(np.unique(v))==len(v)
    print("controls",b.j.value_counts().to_dict(),b.k.nunique(),
          fmt(abs(a.jump-b.jump).mean(),abs(np.log(a.p/b.p)).mean(),abs(np.log(a.n/b.n)).mean()))
    i,j,ids = a.k.to_numpy(),b.k.to_numpy(),a.u.to_numpy()
    def show(key,tag,mask,full):
        if not mask.any():
            return
        x,y = [z[key].to_numpy()[mask] for z in (a,b)]
        ok = report(d,i[mask],ids[mask],ids[mask],x,y,tag,annual=full,detail=full)
        if full and ok.any():
            crossdates(d,i[mask][ok],j[mask][ok],(x-y)[ok],tag)
    for key in ("jump","before","after","oneEnd","outer","wouter","fifth","late",
                "change","positive","retain"):
        show(key,key,np.ones(len(a),bool),True)
    common = a[["wouter","late"]].notna().all(axis=1).to_numpy()&b[["wouter","late"]].notna().all(axis=1).to_numpy()
    for tag,m in (("common",common),("up",common&(a.s.to_numpy()>0)),("down",common&(a.s.to_numpy()<0)),
                  ("ten",common&(b.j.to_numpy()==31)),("eleven",common&(b.j.to_numpy()==91)),
                  ("two",common&(b.j.to_numpy()==181))):
        for key in ("jump","before","after","oneEnd","outer","wouter","fifth","late","retain"):
            show(key,tag+" "+key,m,False)


if __name__=="__main__":
    run(load())
