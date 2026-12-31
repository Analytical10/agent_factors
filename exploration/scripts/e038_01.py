"""E038. 独立股票同步大动时，稀疏成交组的分钟反应与随后追赶。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .minute_compare import grid,cents,valid_count
from .event_paths import logbp,report,fmt,grouped,delete


def classify(p,pos,ref):
    times = np.r_[16:116,136:233]
    ready = pos[times]&pos[times-1]&ref[None,:]
    n = ready.sum(axis=1)
    c = np.where(ready,p[times],1)
    base = np.where(ready,p[times-1],1)
    r = 10000*np.log(c/base)
    mean = r.sum(axis=1)/np.maximum(1,n)
    share = (np.sign(mean[:,None])*r>0).sum(axis=1)/np.maximum(n,1)
    sufficient = n>=250
    jump = sufficient&(np.abs(mean)>=10)&(share>=.55)
    chosen = []
    for h in np.flatnonzero(jump):
        j = times[h]
        if not chosen or j-chosen[-1][0]>=16:
            chosen.append((int(j),float(mean[h]),float(share[h]),int(n[h])))
    return [len(times),sufficient.sum(),jump.sum(),len(chosen)],chosen


def context(d,parity):
    h = d.daily
    ref = np.array([int(code[5])%2==parity for code in d.eligible.columns])
    A = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    sector = h["industry"].to_numpy()
    return ref,np.log(A.where(A>0)).to_numpy(),sector


def pairs(d,k,ids,m,ctx,tally,derive=None):
    ref,lnA,sector = ctx
    p,prec = cents(m["close"])
    yes,zero = valid_count(m["volume"],m["amount"],m["count"])
    pos = yes&prec
    group = sector[k,ids]
    hist = lnA[k,ids]
    source = ref[ids]
    counts,chosen = classify(p,pos,source)
    tally[:4] += counts
    frames = []
    for j,shock,fraction,n0 in chosen:
        total = m["count"][j-10:j].sum(axis=0)
        ready = (~source)&pos[j-10:j].all(axis=0)&pd.notna(group)&np.isfinite(hist)
        a,b = ready&(total<=200),ready&(total>=500)
        tally[4:7] += [ready.sum(),a.sum(),b.sum()]
        before = 10000*np.log(np.where(ready,p[j-1],1)/np.where(ready,p[j-10],1))
        level = np.log(np.where(ready,p[j-1],1))
        fs = [(level[None,:],.50),(hist[None,:],.25),(before[None,:],30.)]
        _,u,v = match(a[None,:],b[None,:],fs,1,equal=group[None,:])
        if not len(u):
            continue
        assert np.all(group[u]==group[v]) and not source[np.r_[u,v]].any()
        tally[7:9] += [1,len(u)]
        sign = np.sign(shock)
        frame = {"k":k,"u":ids[u],"v":ids[v],"j":j,"shock":shock,
                 "breadth":fraction,"nref":n0,"industry":group[u]}
        for label,x in (("a",u),("b",v)):
            def put(key,val):
                frame[label+"_"+key] = val
            def change(left,right):
                ok = pos[j+left,x]&pos[j+right,x]
                return np.where(ok,10000*sign*np.log(np.where(ok,p[j+right,x],1)/
                                                     np.where(ok,p[j+left,x],1)),np.nan)
            put("n",total[x]/10)
            put("p",p[j-1,x]/100)
            put("A",np.exp(hist[x]))
            put("prior",before[x]*sign)
            put("pre1",change(-2,-1))
            put("hit",change(-1,0))
            put("next",change(0,1))
            put("rest",change(1,5))
            put("follow",change(0,5))
            put("net",change(-1,5))
            put("empty",100*zero[j,x])
            put("same",np.where(pos[j,x],100*(p[j,x]==p[j-1,x]),np.nan))
            put("complete",pos[j:j+6,x].all(axis=0))
            if derive is not None:
                for key,values in derive(m,j,x,sign,pos,p).items():
                    put(key,values)
        frames.append(pd.DataFrame(frame))
    return frames


def collect(d,offset=0,parity=0,extra=(),derive=None):
    panel(d)
    ctx = context(d,parity)
    print("source,observe",ctx[0].sum(),(~ctx[0]).sum())
    days = list(range(20+offset,len(d.eligible),3))
    frames,missing = [],[]
    tally = np.zeros(9,np.int64)
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("count",)+extra)
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        frames.extend(pairs(d,k,ids,m,ctx,tally,derive))
        if t%80==0:
            print("read",t,len(days),tally.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("candidate times,adequate,triggered,kept,ready,low,high,paired shocks,pairs")
    print("tally",tally.tolist())
    if not frames:
        print("no pairs")
        return None
    f = pd.concat(frames,ignore_index=True)
    assert not f.duplicated(["k","j","u"]).any() and not f.duplicated(["k","j","v"]).any()
    print("paired dates,shocks,industries",f.k.nunique(),(f.k*300+f.j).nunique(),f.industry.nunique())
    print("mean abs shock,breadth,ref",fmt(f.shock.abs().mean(),f.breadth.mean(),f.nref.mean()))
    return f


def check(d,f,key,title=None,annual=True,detail=True):
    if not len(f):
        return
    name = title or key
    k,u,v = (f[s].to_numpy() for s in ("k","u","v"))
    x,y = [f[prefix+"_"+key].to_numpy() for prefix in ("a","b")]
    ok = report(d,k,u,v,x,y,name,annual=annual,detail=detail)
    if ok.any() and detail:
        z = (x-y)[ok]
        g = (300*f.k+f.j).to_numpy()[ok]
        total,num = grouped(z,g)
        sec = pd.factorize(f.industry.to_numpy()[ok])[0]
        sx,sn = grouped(z,sec)
        print("shock",name,len(num),int((total>0).sum()),len(sn),int((sx>0).sum()),
              fmt((total/num).mean(),(sx/sn).mean(),*delete(z,g)))


def run(d):
    f = collect(d)
    if f is None:
        return
    for key in ("n","p","A","prior","pre1","same","empty"):
        check(d,f,key,annual=False,detail=False)
    for key in ("hit","next","rest","follow","net"):
        check(d,f,key)
    common = f[f.a_complete&f.b_complete]
    for p in ("a","b"):
        a = common[p+"_hit"]+common[p+"_next"]+common[p+"_rest"]-common[p+"_net"]
        assert np.abs(a).max()<1e-7
    for label,mask in (("full",np.ones(len(common),bool)),("up",common.shock>0),
                       ("down",common.shock<0),("am",common.j<121),("pm",common.j>=121)):
        for key in ("hit","next","follow"):
            check(d,common[mask],key,label+" "+key,annual=label in ("full","up","down"),detail=label=="full")


if __name__=="__main__":
    run(load(industry=True))
