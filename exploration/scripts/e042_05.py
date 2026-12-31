"""E042 深入 4。历史固定分母，按各刻钟结束的先后选取并配对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .event_paths import logbp,report,fmt
from .e042_01 import START,BLOCK
from .e042_02 import direct
from .e042_03 import ten
from .e042_04 import moves,used_twice


def amounts(m,idx):
    a,v = [m[key][idx] for key in ("amount","volume")]
    ok = np.isfinite(a+v)&(((a>0)&(v>0))|((a==0)&(v==0)))
    z = a.sum(axis=1)
    return np.where(ok.all(axis=1)&(z>0),z,np.nan)


def pick(m,slot,u,v,fs,sec,filters):
    if not len(u) or not len(v):
        return
    good = sec[u,None]==sec[v]
    cost = np.zeros(good.shape,float)
    for x,tol in fs:
        delta = abs(x[u,None]-x[v])/tol
        good &= delta<=1
        cost += delta
    a,b = np.where(good)
    if not len(a):
        return
    filters[:2] += [len(a),len(np.unique(a))]
    x,y = u[a],v[b]
    j = np.full(len(a),slot,int)
    r,pre = moves(m,j,x)
    s,lag = moves(m,j,y)
    eligible = np.isfinite(r+s+pre+lag)&(direct(r)*direct(s)>0)
    filters[2] += eligible.sum()
    eligible &= (abs(r-s)<=20)&(abs(pre-lag)<=20)
    options = np.flatnonzero(eligible)
    filters[3:] += [len(options),len(np.unique(x[options]))]
    if not len(options):
        return
    dist = cost[a,b]+abs(r-s)/20+abs(pre-lag)/20
    used = np.zeros(len(sec),bool)
    keep = []
    for z in options[np.argsort(dist[options],kind="stable")]:
        if not (used[x[z]] or used[y[z]]):
            used[x[z]]=used[y[z]]=True
            keep.append(z)
    return x[keep],y[keep],j[keep],r[keep],s[keep],pre[keep],lag[keep]


def gather(d):
    h = d.daily
    def logged(z):
        return np.log(z.where(z>0)).to_numpy(float)
    fs0 = [(logged(h["raw_close"].astype(float).shift()),.55),
           (logged(h["float_mv"].astype(float).shift()),.80),
           (logged(logbp(h["high"],h["low"]).shift().rolling(20).mean()),.25)]
    sector0 = h["industry"].shift().to_numpy()
    history = np.full((20,27,d.eligible.shape[1]),np.nan)
    until = np.zeros(d.eligible.shape[1],int)
    frames,missing = [],[]
    tally = np.zeros(10,np.int64)
    filters = np.zeros(5,np.int64)
    for k,t in enumerate(d.eligible.index):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(t.date()))
            history[k%20] = np.nan
            continue
        now = amounts(m,BLOCK)
        earlier = amounts(m,START[:,None]+np.arange(-11,-1))
        hist = history[:,:,ids]
        base = np.median(hist[:,0],axis=0)
        usual = hist[:,1:14].mean(axis=0)
        past = hist[:,14:].mean(axis=0)
        scale = now/base
        ratio = np.log(earlier/past)
        sec = sector0[k,ids]
        fixed = [(x[k,ids],tol) for x,tol in fs0]
        ok = np.isfinite(base)&pd.notna(sec)
        for x,_ in fixed:
            ok &= np.isfinite(x)
        seen = np.zeros(len(ids),bool)
        tally[:2] += [len(ids),ok.sum()]
        for slot,start in enumerate(START):
            a = scale[slot]
            mu = usual[slot]
            active = ok&np.isfinite(a+mu)
            high = active&(a>=.20)&(a>=2.5*mu)
            fresh = high&~seen
            seen |= high
            if slot==6:
                tally[2] += fresh.sum()
                continue
            v0 = ratio[slot]
            avail = active&np.isfinite(v0)&(until[ids]<=k)
            u = np.flatnonzero(fresh&avail)
            v = np.flatnonzero(avail&~seen&(a<=.15)&(a<=2*mu))
            tally[3:6] += [fresh.sum(),len(u),len(v)]
            fs = fixed+[(v0,.50)]
            chosen = pick(m,slot,u,v,fs,sec,filters)
            if chosen is None:
                continue
            u,v,j,r,s,pre,lag = chosen
            sign = direct(r)
            assert (sign*direct(s)>0).all() and (sec[u]==sec[v]).all() and not used_twice(u,v)
            until[ids[np.r_[u,v]]] = k+2
            data = {"k":k,"u":ids[u],"v":ids[v],"j":j,"dir":sign}
            for label,x,part,left in (("a",u,r,pre),("b",v,s,lag)):
                post = ten(m,START[j]+16,x)*sign
                data[label+"after"] = post
                data[label+"go"] = np.where(np.isfinite(post),100.*(post>0),np.nan)
                data[label+"flat"] = np.where(np.isfinite(post),100.*(abs(post)<1e-6),np.nan)
                data[label+"part"] = sign*part
                data[label+"pre"] = sign*left
                data[label+"share"] = 100*a[x]
                data[label+"typical"] = 100*mu[x]
                for key,(z,_) in zip(("price","size","hist","vol"),fs):
                    data[label+key] = z[x]
            tally[6:] += [1,len(u),np.isfinite(data["aafter"]+data["bafter"]).sum(),
                          len(np.unique(j))]
            frames.append(pd.DataFrame(data))
        # 仅供明天及以后参照。
        total = now.sum(axis=0)
        rec = history[k%20]
        rec[:] = np.nan
        rec[0,ids] = total
        rec[1:14,ids] = now/total
        rec[14:,ids] = earlier
        if (k+1)%160==0:
            print("read",k+1,len(d.eligible),tally.tolist(),flush=True)
    print("days,missing",len(d.eligible),missing)
    print("tally n,history,lunch,fresh,available,ctrl slots,matched slots,pairs,both,slot check",tally.tolist())
    print("filters possible,candidates,same dir,same path,candidates",filters.tolist())
    if frames:
        f = pd.concat(frames,ignore_index=True)
        print("matched dates",f.k.nunique())
        stacked = pd.concat([f[["k",side]].rename(columns={side:"s"}) for side in ("u","v")])
        assert (stacked.sort_values("k").groupby("s").k.diff().dropna()>=2).all()
        return f


def run(d):
    panel(d)
    f = gather(d)
    if f is None:
        return
    print("clock",np.bincount(f.j.to_numpy(),minlength=13).tolist())
    print("balance avg |part|,|pre|",fmt(abs(f.apart-f.bpart).mean(),abs(f.apre-f.bpre).mean()))
    def show(g,key,label,annual=True,detail=False):
        if not len(g):
            return
        i,u,v = [g[t].to_numpy() for t in ("k","u","v")]
        x,y = [g[p+key].to_numpy() for p in ("a","b")]
        report(d,i,u,v,x,y,label,annual=annual,detail=detail)
    for key in ("size","price","hist","vol","share","typical","pre","part","after","go","flat"):
        show(f,key,key,annual=key in ("pre","part","after","go"),detail=key in ("after","go"))
    assert (f.apart>0).all() and (f.bpart>0).all()
    for name,flag in (("up",f["dir"]>0),("down",f["dir"]<0),("am",f.j<7),("pm",f.j>=7),
                      ("notBigger",f.apart<=f.bpart),("bigger",f.apart>f.bpart)):
        for key in ("part","pre","after","go"):
            show(f[flag],key,name+" "+key,annual=False,detail=key=="after")
    g = f[f.aafter.notna()&f.bafter.notna()]
    for key in ("part","pre","after","go"):
        show(g,key,"full "+key,annual=False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
