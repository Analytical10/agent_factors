"""E042 深入 3。同业同刻钟双重价格路径配对，检查随后十分钟差距。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e042_01 import START,daily,shares,endpoints
from .e042_02 import direct
from .e042_03 import ten
from .event_paths import report,fmt


def moves(m,j,x):
    first,last = endpoints(m,j,x)
    return 10000*np.log(last/first),ten(m,START[j]-11,x)


def pair(m,p,hit,local,sector,a,b,tally):
    relslot = np.where(hit,p,-np.inf).argmax(axis=0)
    u,v = np.flatnonzero(a&(relslot!=6)),np.flatnonzero(b)
    tally[0] += len(u)
    if not len(u) or not len(v):
        return
    valid = sector[u,None]==sector[v]
    cost = np.zeros(valid.shape,float)
    for f,tol in local:
        z = abs(f[0,u,None]-f[0,v])/tol
        valid &= z<=1.
        cost += z
    ia,ib = np.where(valid)
    if not len(ia):
        return
    tally[1:3] += [len(ia),len(np.unique(ia))]
    x,y = u[ia],v[ib]
    j = relslot[x]
    r,pre = moves(m,j,x)
    s,lag = moves(m,j,y)
    ok = np.isfinite(r+s+pre+lag)&(direct(r)*direct(s)>0)
    tally[3] += ok.sum()
    ok &= (abs(r-s)<=20)&(abs(pre-lag)<=20)
    tally[4:6] += [ok.sum(),len(np.unique(x[ok]))]
    choices = np.flatnonzero(ok)
    if not len(choices):
        return
    dist = cost[ia,ib]+abs(r-s)/20+abs(pre-lag)/20
    used = np.zeros(len(a),bool)
    keep = []
    for z in choices[np.argsort(dist[choices],kind="stable")]:
        if not (used[x[z]] or used[y[z]]):
            used[x[z]]=True
            used[y[z]]=True
            keep.append(z)
    return x[keep],y[keep],j[keep],r[keep],s[keep],pre[keep],lag[keep]


def gather(d):
    h = daily(d)
    prev = d.daily["raw_close"].astype(float).shift().to_numpy()
    fs = [(np.log(prev),.55),(h["size"],.80),
          (np.log(np.where(h["hist"]>0,h["hist"],np.nan)),.25),(h["vol"],.50)]
    ring = np.full((20,len(START),d.eligible.shape[1]),np.nan)
    until = np.zeros(d.eligible.shape[1],int)
    frames,missing = [],[]
    tally = np.zeros(9,np.int64)
    filtering = np.zeros(6,np.int64)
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
        sector = h["sec"][k,ids]
        ready = np.isfinite(p+usual).all(axis=0)&pd.notna(sector)
        local = [(x[k,ids][None,:],tol) for x,tol in fs]
        for x,_ in local:
            ready &= np.isfinite(x[0])
        hit = (p>=.20)&(rel>=2.5)
        a,b = ready&hit.any(axis=0),ready&(p<=.15).all(axis=0)&(rel<=2).all(axis=0)
        free = until[ids]<=k

        chosen = pair(m,p,hit,local,sector,a&free,b&free,filtering)
        tally[:6] += [len(ids),ready.sum(),a.sum(),b.sum(),(a&free).sum(),(b&free).sum()]
        if chosen is not None:
            u,v,j,r,s,pre,lag = chosen
            sign = direct(r)
            assert np.all(sign*direct(s)>0) and np.all(sector[u]==sector[v])
            assert np.all(j!=6) and not used_twice(u,v)
            until[ids[np.r_[u,v]]] = k+2
            data = {"k":k,"u":ids[u],"v":ids[v],"j":j,"dir":sign}
            for label,x,part,left in (("a",u,r,pre),("b",v,s,lag)):
                post = ten(m,START[j]+16,x)*sign
                data[label+"after"] = post
                data[label+"go"] = np.where(np.isfinite(post),100.*(post>0),np.nan)
                data[label+"flat"] = np.where(np.isfinite(post),100.*(abs(post)<1e-6),np.nan)
                data[label+"part"] = sign*part
                data[label+"pre"] = sign*left
                data[label+"share"] = 100*p[j,x]
                for key,(z,_) in zip(("price","size","hist","vol"),local):
                    data[label+key] = z[0,x]
            tally[6:] += [1,len(u),np.isfinite(data["aafter"]+data["bafter"]).sum()]
            frames.append(pd.DataFrame(data))
        if (k+1)%160==0:
            print("read",k+1,len(d.eligible),tally.tolist(),flush=True)
    print("days,missing",len(d.eligible),missing)
    print("tally n,ready,spike,reg,e,c,dates,pairs,both",tally.tolist())
    print("filters no lunch,possible,candidates,same dir,same path,candidates",filtering.tolist())
    if frames:
        return pd.concat(frames,ignore_index=True)


def used_twice(u,v):
    return len(np.unique(np.r_[u,v]))<2*len(u)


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
    for key in ("size","price","hist","vol","share","pre","part","after","go","flat"):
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
