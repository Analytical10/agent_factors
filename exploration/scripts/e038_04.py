"""E038 深入 3。检验强弱起点的延续差异是否依赖参考股中间走势。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count
from .e038_01 import context,check
from .e038_03 import comparisons
from .daily_pairs import match
from .event_paths import fmt


def enrich(m,ids,ctx,ff):
    if not ff:
        return
    p,prec = cents(m["close"])
    pos = valid_count(m["volume"],m["amount"],m["count"])[0]&prec
    for z in ff:
        j = z.j.iloc[0]
        sign = np.sign(z.shock.iloc[0])
        live = ctx[0][ids]&pos[j-1:j+6].all(axis=0)
        for n,a,b in (("first",0,1),("front",1,3),("back",3,5)):
            z[n] = (10000*sign*np.log(p[j+b,live]/p[j+a,live])).mean() if live.sum()>=250 else np.nan
        assert np.allclose(z.front+z.back,z.m,equal_nan=True)


def compare(d,f,which,split):
    if f.empty:
        return
    q = f.groupby(["k","j"],as_index=False,sort=True).agg(
        a=("a_rest","mean"),b=("b_rest","mean"),market=("m","first"),
        start=("first","first"),mid=("front","first"),batch=("batch","first"),
        shock=("shock","first"),big=("big","first"),pairs=("u","size"))
    q["diff"] = q.a-q.b
    yrs = d.eligible.index[q.k.to_numpy()].year.to_numpy()
    q["yr"] = yrs
    if not split:
        for big,tag in ((True,"shock"),(False,"flat")):
            x = q[q.big==big]
            if len(x):
                print("equal",which,tag,len(x),x.k.nunique(),x.pairs.sum(),
                      fmt(x.market.mean(),x.a.mean(),x.b.mean(),x["diff"].mean()))
                check(d,f[f.big==big],"rest",which+" "+tag)
    def row(name):
        return q[name].to_numpy()[None,:]
    cell = yrs*8+4*q.batch.to_numpy()+2*(q.j.to_numpy()>=121)+(q.shock.to_numpy()>0)
    fs = [(row("market"),2.),(row("j"),30.)]
    if split:
        fs.extend([(row("start"),3.),(row("mid"),4.)])
    _,u,v = match(row("big"),~row("big"),fs,equal=cell[None,:])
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

    for fld in ("start","mid"):
        print("balance",which,fld,fmt(a[fld].mean(),b[fld].mean(),abs(a[fld]-b[fld]).mean()))
    for part,mask in (("even",a.batch==0),("odd",a.batch==1),("up",a.shock>0),("down",a.shock<0)):
        if mask.any():
            s,t = a[mask],b[mask]
            print("subs",which,part,int(mask.sum()),fmt(s["diff"].mean(),t["diff"].mean(),
                  (s["diff"]-t["diff"]).mean()))
    if split:
        for tag,pick in (("large",a),("small",b)):
            b0 = f.merge(pick[["k","j"]],on=["k","j"],how="inner",validate="many_to_one")
            assert len(b0)==pick.pairs.sum()
            print("sample",which,tag,len(b0),b0.u.nunique(),b0.v.nunique(),b0.k.nunique(),
                  b0.industry.nunique())
            for key in ("n","p","A","prior","hit","next","rest"):
                m = b0.groupby(["k","j"])[["a_"+key,"b_"+key]].mean()
                print("same",which,tag,key,fmt(*m.mean(),(m.iloc[:,0]-m.iloc[:,1]).mean()))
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
    contexts = [context(d,a) for a in (0,1)]
    tally = np.zeros((2,6),np.int64)
    totals = np.zeros(4,np.int64)
    frames,missing = [],[]
    days = [k for k in range(20,len(d.eligible)) if (k-20)%3!=2]
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("count",))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        g = (k-20)%3
        ctx = contexts[g]
        ff = comparisons(d,k,ids,m,ctx,tally,totals)
        enrich(m,ids,ctx,ff)
        for z in ff:
            z["batch"] = g
        frames.extend(ff)
        if t%120==0:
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

    print("common,quiet",ok.sum(),(ok&(f.m.abs()<=4)).sum())
    for name,mask in (("reverse",f.m< -4),("extend",f.m>4)):
        compare(d,f[ok&mask],name,False)
        compare(d,f[ok&mask],name+"path",True)


if __name__=="__main__":
    run(load(industry=True))
