"""E042 深入 2。固定配对，分开段前段后并等长核对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents
from .daily_pairs import match
from .e042_01 import START,daily,shares,endpoints
from .e042_02 import direct
from .event_paths import report,fmt


def ten(m,start,x):
    idx = start[:,None]+np.arange(10)
    col = x[:,None]
    assert np.all((idx[:,0]//121)==(idx[:,-1]//121))
    (o,po),(c,pc),(h,ph),(l,pl) = [cents(m[key][idx,col]) for key in ("open","close","high","low")]
    ok = po&pc&ph&pl&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    ok &= (m["volume"][idx,col]>0)&(m["amount"][idx,col]>0)
    live = ok.all(axis=1)
    return 10000*np.log(np.where(live,c[:,-1],np.nan)/np.where(live,o[:,0],np.nan))


def evaluate(m,h,k,ids,j,x):
    first,last = endpoints(m,j,x)
    start,valid0 = cents(h["start"][k,ids[x]]/100)
    end,valid1 = cents(h["end"][k,ids[x]]/100)
    start = np.where(valid0,start,np.nan)
    end = np.where(valid1,end,np.nan)
    prev,next0 = START[j]-2,START[j]+16
    left,pl = cents(m["close"][prev,x])
    (right,pr),(c,pc),(hi,ph),(lo,pn) = [cents(m[key][next0,x]) for key in ("open","close","high","low")]
    vl = pl&(m["volume"][prev,x]>0)&(m["amount"][prev,x]>0)
    vr = pr&pc&ph&pn&(lo<=np.minimum(right,c))&(hi>=np.maximum(right,c))
    vr &= (m["volume"][next0,x]>0)&(m["amount"][next0,x]>0)
    left,right = np.where(vl,left,np.nan),np.where(vr,right,np.nan)
    def move(o,c):
        return 10000*np.log(c/o)
    part = move(first,last)

    before,after = move(start,left),move(right,end)
    pre = np.full(len(x),np.nan)
    post = np.full(len(x),np.nan)
    can = j!=6
    if can.any():
        pre[can] = ten(m,START[j[can]]-11,x[can])
        post[can] = ten(m,START[j[can]]+16,x[can])
    all0 = np.isfinite(before+after+part)
    result = {"full":all0,"sum":part*direct(before+after),"part":abs(part)}
    for key,move0 in (("left",before),("right",after),("pre",pre),("post10",post)):
        result[key] = part*direct(move0)
        result[key+"Go"] = move0*direct(part)
        result[key+"Agree"] = np.where(np.isfinite(part+move0),100.*(direct(part)*direct(move0)>0),np.nan)
    for tag,a,b in (("long","left","right"),("short","pre","post10")):
        for extra in ("","Go","Agree"):
            result[tag+extra] = result[a+extra]-result[b+extra]
    return result


def gather(d):
    h = daily(d)
    prev = d.daily["raw_close"].astype(float).shift().to_numpy()
    fs = [(np.log(prev),.55),(h["size"],.80),
          (np.log(np.where(h["hist"]>0,h["hist"],np.nan)),.25),(h["vol"],.50)]
    ring = np.full((20,len(START),d.eligible.shape[1]),np.nan)
    until = np.zeros(d.eligible.shape[1],int)
    frames,missing = [],[]
    tally = np.zeros(9,np.int64)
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
        _,u,v = match((a&free)[None,:],(b&free)[None,:],local,equal=sector[None,:])
        tally[:8] += [len(ids),ready.sum(),a.sum(),b.sum(),(a&free).sum(),
                      (b&free).sum(),int(len(u)>0),len(u)]
        if len(u):
            assert (sector[u]==sector[v]).all()
            until[ids[np.r_[u,v]]] = k+2
            j = np.where(hit[:,u],p[:,u],-np.inf).argmax(axis=0)
            data = {"k":k,"u":ids[u],"v":ids[v],"j":j}
            for label,x in (("a",u),("b",v)):
                vals = evaluate(m,h,k,ids,j,x)
                vals["share"] = 100*p[j,x]
                for key,z in vals.items():
                    data[label+key] = z
                for key,(z,_) in zip(("price","size","hist","vol"),local):
                    data[label+key] = z[0,x]
            tally[8] += (data["afull"]&data["bfull"]).sum()
            frames.append(pd.DataFrame(data))
        if (k+1)%160==0:
            print("read",k+1,len(d.eligible),tally.tolist(),flush=True)
    print("days,missing",len(d.eligible),missing)
    print("tally n,ready,spike,reg,e,c,dates,pairs,both",tally.tolist())
    if frames:
        return pd.concat(frames,ignore_index=True)


def run(d):
    panel(d)
    f = gather(d)
    assert len(f)==16626 and (f.afull&f.bfull).sum()==16423
    assert np.bincount(f.j.to_numpy()).tolist()==[953,1206,1908,1740,1162,973,825,1338,1107,993,1150,1284,1987]
    base = f[f.afull&f.bfull]
    z = base.asum-base.bsum
    assert abs(z.mean()-12.09)<.001
    print("coverage",len(f),len(base),int((base.j==6).sum()))
    def show(g,key,title,full=True):
        if len(g):
            i,u,v = [g[name].to_numpy() for name in ("k","u","v")]
            x,y = [g[q+key].to_numpy() for q in ("a","b")]
            report(d,i,u,v,x,y,title,annual=full,detail=full)
    for key in ("left","right","long","leftAgree","rightAgree","longAgree","leftGo","rightGo"):
        show(base,key,key)
    eligible = base[base.j!=6]
    for key in ("pre","post10","short","preAgree","post10Agree","shortAgree","preGo","post10Go","shortGo"):
        show(eligible,key,key)
    ok = eligible.ashort.notna()&eligible.bshort.notna()
    g = eligible[ok]
    print("short eligible",len(eligible),len(g))
    for name,b in (("both",g),("am",g[g.j<7]),("pm",g[g.j>=7])):
        for key in ("part","sum","left","right","pre","post10","preAgree","post10Agree","preGo","post10Go"):
            show(b,key,name+" "+key,False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
