"""E042 深入 1。去掉方向筛选，分离刻钟波动规模与含有该段的方向标签。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents
from .daily_pairs import match
from .e042_01 import START,daily,shares,endpoints
from .event_paths import report,fmt


def direct(x):
    return np.where(abs(x)<=1e-6,0.,np.sign(x))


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
    total = move(start,end)
    other = move(start,first)+move(last,end)
    outer = move(start,left)+move(right,end)
    ok = np.isfinite(part+total)
    assert np.allclose(total[ok],(part+other)[ok],atol=1e-6)
    whole = part*direct(total)
    outside = part*direct(other)
    buffered = part*direct(outer)
    neutral = .5*part*(direct(other+part)-direct(other-part))
    # 仅作两个方向各半的代数参照，不构造股票的路径。
    assert np.all(neutral[ok]>=-1e-7) and np.all(neutral[ok]<=abs(part[ok])+1e-7)
    flipped = np.where(ok,100.*(direct(total)*direct(other)<0),np.nan)
    return {"abs":abs(part),"whole":whole,"outside":outside,"buffered":buffered,
            "flipped":flipped,"neutral":neutral,"excess":whole-neutral,
            "other":abs(other),"shareT":abs(total),
            "full":np.isfinite(whole+outside+buffered)}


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
    if f is None:
        return
    assert not f.duplicated(["k","u"]).any() and not f.duplicated(["k","v"]).any()
    print("clock",np.bincount(f.j.to_numpy(),minlength=13).tolist())
    def show(g,key,name,full=True):
        if not g.empty:
            i,u,v = (g[t].to_numpy() for t in ("k","u","v"))
            x,y = (g[prefix+key].to_numpy() for prefix in ("a","b"))
            report(d,i,u,v,x,y,name,annual=full,detail=full)
    for key in ("price","size","hist","vol","share","other","shareT"):
        show(f,key,key,False)
    for key in ("abs","whole","outside","buffered","neutral","excess","flipped"):
        show(f,key,key)
    z = f[f.afull&f.bfull]
    for label,g in (("common",z),("am",z[z.j<7]),("pm",z[z.j>=7])):
        for key in ("abs","whole","outside","buffered","neutral","excess","flipped"):
            show(g,key,label+" "+key,False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
