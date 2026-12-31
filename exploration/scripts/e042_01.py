"""E042。成交额集中于异常活跃的一刻钟，日内位移和跨日延续有何区别。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents
from .daily_pairs import match
from .event_paths import logbp,report,paths,segments,fmt
from .missing_legs import loss


START = np.r_[16:121:15,136:226:15]
BLOCK = START[:,None]+np.arange(15)
assert len(START)==13 and len(np.unique(BLOCK))==195


def shares(m):
    a,v = (m[key][BLOCK] for key in ("amount","volume"))
    good = np.isfinite(a+v)&(((a>0)&(v>0))|((a==0)&(v==0)))
    amt = a.sum(axis=1)
    ok = good.all(axis=(0,1))&(amt>0).all(axis=0)
    p = np.full_like(amt,np.nan)
    p[:,ok] = amt[:,ok]/amt[:,ok].sum(axis=0)
    assert np.allclose(p[:,ok].sum(axis=0),1.)
    return p


def daily(d):
    h = d.daily
    raw = h["raw_close"].astype(float)
    a = h["amount"].astype(float)
    A = logbp(h["high"],h["low"])
    avg = A.shift().rolling(20).mean()
    ref = a.shift().rolling(20).median()
    x = logbp(h["close"],h["open"])
    op,ok = cents((h["open"].astype(float)*raw/h["close"].astype(float)).to_numpy())
    op = np.where(ok,(h["open"].astype(float)*raw/h["close"].astype(float)).to_numpy()*100,np.nan)
    return {"direction":x.to_numpy(),"amp":A.to_numpy(),"hist":avg.to_numpy(),
            "prior":x.shift().to_numpy(),"prev5":logbp(h["close"].shift(),h["close"].shift(6)).to_numpy(),
            "gapT":logbp(h["open"],h["preclose"]).to_numpy(),
            "vol":np.log(a.where(a>0)/ref.where(ref>0)).to_numpy(),
            "cash":np.log(ref.where(ref>0)).to_numpy(),
            "size":np.log(h["float_mv"].where(h["float_mv"]>0)).to_numpy(),
            "start":op,"end":raw.to_numpy()*100,"sec":h["industry"].to_numpy()}


def features(h):
    return [(h["direction"],60.),(np.log(np.where(h["amp"]>0,h["amp"],np.nan)),.30),
            (np.log(np.where(h["hist"]>0,h["hist"],np.nan)),.25),(h["vol"],.50)]


def endpoints(m,j,x):
    a,b = START[j],START[j]+14
    op,ok = cents(m["open"][a,x])
    hi,q = cents(m["high"][a,x])
    lo,r = cents(m["low"][a,x])
    close,pc = cents(m["close"][a,x])
    last,w = cents(m["close"][b,x])
    pre = ok&q&r&pc&(hi>=np.maximum(op,close))&(lo<=np.minimum(op,close))
    pre &= (m["volume"][a,x]>0)&(m["amount"][a,x]>0)
    post = w&(m["volume"][b,x]>0)&(m["amount"][b,x]>0)
    return np.where(pre,op,np.nan),np.where(post,last,np.nan)


def select(d,h,fs=None):
    if fs is None:
        fs = features(h)
    ring = np.full((20,len(START),d.eligible.shape[1]),np.nan)
    until = np.zeros(d.eligible.shape[1],int)
    tally = np.zeros(11,np.int64)
    frames,missing = [],[]
    for k,t in enumerate(d.eligible.index):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(t.date()))
            ring[k%20] = np.nan
            continue
        p = shares(m)
        usual = ring[:,:,ids].mean(axis=0)
        ring[k%20] = np.nan
        ring[k%20][:,ids] = p
        rel = p/usual
        now = np.isfinite(p).all(axis=0)
        complete = now&np.isfinite(usual).all(axis=0)
        day = h["direction"][k,ids]
        sector = h["sec"][k,ids]
        usable = complete&pd.notna(sector)&(abs(day)>=100)&(abs(day)<400)
        local = [(x[k,ids][None,:],tol) for x,tol in fs]
        for x,_ in local:
            usable &= np.isfinite(x[0])
        hit = (p>=.20)&(rel>=2.5)
        a,b = usable&hit.any(axis=0),usable&(p<=.15).all(axis=0)&(rel<=2).all(axis=0)
        free = until[ids]<=k
        tally[:9] += [len(ids),now.sum(),complete.sum(),usable.sum(),a.sum(),b.sum(),
                      (a&free).sum(),(b&free).sum(),(a&(hit.sum(axis=0)>1)).sum()]
        _,u,v = match((a&free)[None,:],(b&free)[None,:],local,equal=sector[None,:])
        if len(u):
            assert (sector[u]==sector[v]).all() and (np.sign(day[u])==np.sign(day[v])).all()
            until[ids[np.r_[u,v]]] = k+2
            j = np.where(hit[:,u],p[:,u],-np.inf).argmax(axis=0)
            sign = np.sign(day[u])
            frame = {"k":k,"u":ids[u],"v":ids[v],"j":j,"sign":sign}
            for q,x in (("a",u),("b",v)):
                first,last = endpoints(m,j,x)
                start,end = h["start"][k,ids[x]],h["end"][k,ids[x]]
                frame[q+"share"] = 100*p[j,x]
                frame[q+"usual"] = 100*usual[j,x]
                frame[q+"peak"] = p[:,x].max(axis=0)*100
                frame[q+"before"] = sign*10000*np.log(first/start)
                frame[q+"during"] = sign*10000*np.log(last/first)
                frame[q+"after"] = sign*10000*np.log(end/last)
                z = frame[q+"before"]+frame[q+"during"]+frame[q+"after"]
                ok = np.isfinite(z)
                assert np.all(abs(z[ok]-sign[ok]*day[x[ok]])<1e-6)
            frames.append(pd.DataFrame(frame))
            tally[9:] += [1,len(u)]
        if (k+1)%160==0:
            print("read",k+1,len(d.eligible),tally.tolist(),flush=True)
    print("days,missing",len(d.eligible),missing)
    print("eligible,current,20history,movers,burst,diffuse,available1,available2,multiple,dates,pairs")
    print("tally",tally.tolist())
    if not frames:
        return None
    f = pd.concat(frames,ignore_index=True)
    assert f.k.min()>=20
    return f


def describe(d,h,f):
    i,u,v,j,sign = (f[col].to_numpy() for col in ("k","u","v","j","sign"))
    print("clock",np.bincount(j,minlength=len(START)).tolist())
    print("signs",len(i),int((sign>0).sum()),int((sign<0).sum()))
    for key in ("share","usual","peak","before","during","after"):
        x,y = [f[q+key].to_numpy() for q in ("a","b")]
        report(d,i,u,v,x,y,key,annual=key in ("before","during","after"),detail=key=="during")
    for key in ("prior","prev5","gapT","direction"):
        report(d,i,u,v,sign*h[key][i,u],sign*h[key][i,v],key,
               annual=key in ("prior","prev5"),detail=False)
    groups = (("up",sign>0),("down",sign<0),("am",j<7),("pm",j>=7))
    for name,mask in groups:
        report(d,i[mask],u[mask],v[mask],f.aduring.to_numpy()[mask],
               f.bduring.to_numpy()[mask],"during "+name,annual=False,detail=False)
    g,p = segments(d)
    info = [(k,h[k]) for k in ("amp","hist","vol","cash","size")]
    info.append(("price",h["end"]/100))
    paths(d,i,u,v,sign,parts=(g,p),groups=groups,info=info)
    loss(d,i,u,v,sign,g,"gap")
    loss(d,i,u,v,sign,p,"post")


def run(d):
    panel(d)
    h = daily(d)
    f = select(d,h)
    if f is not None:
        describe(d,h,f)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
