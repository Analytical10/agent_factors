"""E057 深入 2。直接同业配对并固定共同的零分事件，区分扣除同行与更换参照。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .e057_01 import features,observe
from .e036_05 import outside
from .daily_pairs import match
from .event_paths import segments,report


def held(d,base,peer,z,q):
    sec = d.daily["industry"].to_numpy()
    total = np.zeros(q.shape,bool)
    def membership(idx):
        i,u,v = idx
        total[i,u] = total[i,v] = True
        return dict(zip(zip(i,u),v))
    raw,new = membership(base),membership(peer)
    keys = sorted(set(raw)&set(new))
    i,u = np.array(keys,int).T
    v = np.array([raw[k] for k in keys])
    w = np.array([new[k] for k in keys])
    sign = q[i,u]
    assert (sec[i,u]==sec[i,w]).all()
    print("common",len(i),len(set(u)),len(set(v)),len(set(w)),len(set(i)),int((v==w).sum()),
          int((sec[i,u]==sec[i,v]).sum()))
    gap,post = segments(d)
    a,b = [outside(f,sec,total) for f in (gap,post)]
    def mask(x):
        return np.isfinite(x[i,u]+x[i,v]+x[i,w])
    seen = mask(gap)&mask(post)
    clean = seen&mask(a)&mask(b)
    print("held",int(seen.sum()),int(clean.sum()),int((clean&(v!=w)).sum()),
          int((clean&(sec[i,v]!=sec[i,u])).sum()),int((i+1==len(gap)).sum()))
    for key in ("net","body","gapT","amp","lprice","relative","hist","size","past","step"):
        f = z[key]
        report(d,i,u,w,f[i,u]-f[i,w],f[i,u]-f[i,v],"switch"+key,annual=False,detail=False)
    for tag,f,g in (("gap",gap,a),("post",post,b)):
        x,y = [sign*(f[i,u]-f[i,k]) for k in (v,w)]
        cx,cy = [sign*(g[i,u]-g[i,k]) for k in (v,w)]
        assert np.allclose(y[clean],cy[clean])
        for name,m,l,r in (("seen",seen,y,x),("fixed",clean,y,x),("adjust",clean,cx,x),
                            ("extra",clean,y,cx),("changed",clean&(v!=w),y,cx)):
            report(d,i[m],u[m],w[m],l[m],r[m],name+tag)
        for name,m in (("up",sign>0),("down",sign<0),("low",z["price"][i,u]<10),("high",z["price"][i,u]>=10)):
            t = clean&m
            report(d,i[t],u[t],w[t],y[t],cx[t],"extra"+tag+name,detail=False,annual=tag=="post")


def run(d):
    panel(d)
    ready,q,fs,z = features(d)
    a,b = [ready&(z["ticks"]==k) for k in (0,1)]
    sec = d.daily["industry"].to_numpy()
    codes = pd.factorize(sec.ravel())[0].reshape(sec.shape)
    equal = np.where(codes>=0,2*codes+(q>0),np.nan)
    base = match(a,b,fs,1,equal=q)
    assert base.shape==(3,11570)
    peer = match(a,b,fs,1,equal=equal)
    observe(d,peer,q,z)
    held(d,base,peer,z,q)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
