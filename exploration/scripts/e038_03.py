"""E038 深入 2。对照平稳起点后的相同方向和幅度的共同变化。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count
from .e038_01 import context,check
from .daily_pairs import match
from .event_paths import fmt,delete

def classify(p,pos,ref,k):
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
    flat = sufficient&(np.abs(mean)>0)&(np.abs(mean)<=2)&((times+k)%16==0)
    chosen = []
    for h in np.flatnonzero(jump|flat):
        j = times[h]
        if not chosen or j-chosen[-1][0]>=16:
            chosen.append((int(j),float(mean[h]),float(share[h]),int(n[h])))
    return [len(times),sufficient.sum(),jump.sum(),flat.sum()],chosen




def comparisons(d,k,ids,m,ctx,tally,totals):
    ref,lnA,sector = ctx
    p,prec = cents(m["close"])
    pos = valid_count(m["volume"],m["amount"],m["count"])[0]&prec
    group = sector[k,ids]
    hist = lnA[k,ids]
    source = ref[ids]
    counts,chosen = classify(p,pos,source,k)
    totals += counts
    frames = []
    for j,shock,fraction,n0 in chosen:
        big = abs(shock)>=10
        assert big or 0<abs(shock)<=2
        s = tally[int(big)]
        s[0] += 1
        total = m["count"][j-10:j].sum(axis=0)
        ready = (~source)&pos[j-10:j].all(axis=0)&pd.notna(group)&np.isfinite(hist)
        a,b = ready&(total<=200),ready&(total>=500)
        s[1:4] += [ready.sum(),a.sum(),b.sum()]
        before = 10000*np.log(np.where(ready,p[j-1],1)/np.where(ready,p[j-10],1))
        level = np.log(np.where(ready,p[j-1],1))
        fs = [(level[None,:],.50),(hist[None,:],.25),(before[None,:],30.)]
        _,u,v = match(a[None,:],b[None,:],fs,1,equal=group[None,:])
        if not len(u):
            continue
        assert np.all(group[u]==group[v]) and not source[np.r_[u,v]].any()
        s[4:6] += [1,len(u)]

        sign = np.sign(shock)
        live = source&pos[j-1:j+6].all(axis=0)
        market = np.nan
        if live.sum()>=250:
            market = (10000*sign*np.log(p[j+5,live]/p[j+1,live])).mean()
        frame = {"k":k,"j":j,"u":ids[u],"v":ids[v],"big":big,"shock":shock,
                 "industry":group[u],"m":market}
        for prefix,x in (("a",u),("b",v)):
            for name,val in (("n",total[x]/10),("A",np.exp(hist[x])),("p",p[j-1,x]/100),
                             ("prior",before[x]*sign),("complete",pos[j:j+6,x].all(axis=0))):
                frame[prefix+"_"+name] = val
            for key,a,b in (("hit",-1,0),("next",0,1),("rest",1,5)):
                ok = pos[j+a,x]&pos[j+b,x]
                frame[prefix+"_"+key] = np.where(ok,sign*10000*np.log(
                    np.where(ok,p[j+b,x],1)/np.where(ok,p[j+a,x],1)),np.nan)
        frames.append(pd.DataFrame(frame))
    return frames


def summarize(d,f,which):
    if f.empty:
        print(which,"no episodes")
        return
    q = f.groupby(["k","j"],as_index=False,sort=True).agg(
        a=("a_rest","mean"),b=("b_rest","mean"),market=("m","first"),
        shock=("shock","first"),big=("big","first"),pairs=("u","size"))
    q["diff"] = q.a-q.b
    yrs = d.eligible.index[q.k.to_numpy()].year.to_numpy()
    q["yr"] = yrs
    print("anchored",which,"k,j,obs",len(q),len(f))
    for big,tag in ((True,"shock"),(False,"flat")):
        x = q[q.big==big]
        if len(x):
            print("equal",which,tag,len(x),x.k.nunique(),x.pairs.sum(),
                  fmt(x.market.mean(),x.a.mean(),x.b.mean(),x["diff"].mean(),
                      np.median(x["diff"]),100*(x["diff"]>0).mean(),*delete(x["diff"].to_numpy(),x.k.to_numpy())))
            check(d,f[f.big==big],"rest",which+" "+tag)
    def row(name):
        return q[name].to_numpy()[None,:]
    cell = yrs*4+2*(q.j.to_numpy()>=121)+(q.shock.to_numpy()>0)
    _,u,v = match(row("big"),~row("big"),[(row("market"),2.),(row("j"),30.)],
                  equal=cell[None,:])
    print("anchor matched",which,len(u))
    if not len(u):
        return
    a,b = (q.iloc[j].reset_index(drop=True) for j in (u,v))
    assert (a.yr==b.yr).all() and (a.big&~b.big).all()
    for label,mask in [("all",np.ones(len(a),bool))]+[(str(yr),a.yr==yr) for yr in np.unique(a.yr)]:
        s,t = a[mask],b[mask]
        z = s["diff"]-t["diff"]
        print("matchinfo",which,label,len(s),s.k.nunique(),t.k.nunique(),s.pairs.sum(),t.pairs.sum(),
            fmt(s.market.mean(),t.market.mean(),abs(s.market-t.market).mean(),
                s.a.mean(),s.b.mean(),t.a.mean(),t.b.mean(),
                s["diff"].mean(),t["diff"].mean(),z.mean(),np.median(z),100*np.mean(z>0)))
    g = a["diff"].to_numpy()-b["diff"].to_numpy()
    for period in ("day","month"):
        i,j = [d.eligible.index[q0.k.to_numpy()] for q0 in (a,b)]
        left,right = [c.to_period("M").asi8 if period=="month" else c.asi8 for c in (i,j)]
        vals = [g[keep].mean() for date in np.unique(np.r_[left,right])
                if (keep:=(left!=date)&(right!=date)).any()]
        if vals:
            print("leaving",which,period,len(vals),fmt(min(vals),max(vals)))


def run(d):
    panel(d)
    ctx = context(d,0)
    tally = np.zeros((2,6),np.int64)
    totals = np.zeros(4,np.int64)
    frames,missing = [],[]
    days = range(22,len(d.eligible),3)
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("count",))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        frames.extend(comparisons(d,k,ids,m,ctx,tally,totals))
        if t%80==0:
            print("read",t,len(days),tally.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("tally times,ready,shock,flat",totals.tolist())
    print("tally flat,shock anchors;selected stocks,low,high,matched,n",tally.tolist())
    if not frames:
        return
    f = pd.concat(frames,ignore_index=True)
    assert not f.duplicated(["k","j","u"]).any() and not f.duplicated(["k","j","v"]).any()
    assert f.groupby("k").j.apply(lambda v:np.all(np.diff(np.unique(v))>=16)).all()
    for flag,tag in ((True,"large"),(False,"small")):
        z = f[f.big==flag]
        print("gate",tag,len(z),z.k.nunique(),z.industry.nunique(),z.m.notna().sum(),
              (z.a_complete&z.b_complete).sum(),fmt(z.shock.abs().mean()))
        for key in ("p","n","A","prior","hit","next","rest"):
            check(d,z,key,tag+" "+key,annual=key in ("hit","next","rest"),detail=False)
    ok = f.a_complete&f.b_complete&f.m.notna()
    for name,mask in (("reverse",f.m< -4),("quiet",f.m.abs()<=4),("extend",f.m>4)):
        summarize(d,f[ok&mask],name)


if __name__=="__main__":
    run(load(industry=True))
