"""E042 深入 5。锁定顺序选择的配对，只切换成交额分母中段后的部分。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .event_paths import logbp,report,fmt
from .e042_01 import START,BLOCK
from .e042_02 import direct
from .e042_03 import ten
from .e042_04 import used_twice
from .e042_05 import amounts,pick


def compare_amount(data,slot,now,usual,base,u,v):
    for name,x in (("a",u),("b",v)):
        through = now[:slot+1,x].sum(axis=0)
        subsequent = now[slot+1:,x].sum(axis=0)
        proxy = usual[slot+1:,x].sum(axis=0)*base[x]
        projected = now[slot,x]/(through+proxy)
        actual = now[slot,x]/(through+subsequent)
        mu = usual[slot,x]
        def yes(r):
            if name=="a":
                return (r>=.20)&(r>=2.5*mu)
            return (r<=.15)&(r<=2*mu)
        data[name+"projected"] = yes(projected)
        data[name+"actual"] = yes(actual)
        data[name+"good"] = np.isfinite(projected+actual)
        data[name+"surprise"] = 100*(subsequent-proxy)/base[x]
        data[name+"P"] = 100*projected
        data[name+"A"] = 100*actual
        if slot==12:
            assert np.allclose(projected,actual,equal_nan=True)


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
            compare_amount(data,slot,now,usual,base,u,v)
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




def contrast(d,g,p,q,key,label):
    z = (g["a"+key]-g["b"+key]).to_numpy()
    dates = d.eligible.index[g.k.to_numpy()]
    x,y = [m.to_numpy()&np.isfinite(z) for m in (p,q)]
    def diff(mask):
        a,b = z[mask&x],z[mask&y]
        return len(a),len(b),a.mean(),b.mean(),b.mean()-a.mean()
    for tag,m in [("all",np.ones(len(g),bool))]+[(str(k),dates.year==k) for k in np.unique(dates.year)]:
        if (x&m).any() and (y&m).any():
            n1,n2,v1,v2,delta = diff(m)
            print("compare",label,key,tag,n1,n2,fmt(v1,v2,delta))
    for tag,groups in (("day",dates.asi8),("month",dates.to_period("M").asi8)):
        stats = [diff(groups!=k)[-1] for k in np.unique(groups[x|y])
                 if (x&(groups!=k)).any() and (y&(groups!=k)).any()]
        if stats:
            a = np.array(stats)
            print("leave",label,key,tag,len(a),fmt(a.min(),a.max(),np.sqrt((len(a)-1)*np.mean((a-a.mean())**2))))



def run(d):
    panel(d)
    f = gather(d)
    assert len(f)==5544 and f.k.nunique()==1103
    assert (f.aafter.notna()&f.bafter.notna()).sum()==5478
    assert abs((f.aafter-f.bafter).mean()-.537)<.001
    assert np.bincount(f.j,minlength=13).tolist()==[298,579,876,800,484,341,0,340,321,292,415,345,453]
    g = f[f.agood&f.bgood]
    p = g.aprojected & g.bprojected
    q = g.aactual & g.bactual
    last = g.j==12
    assert (p[last]==q[last]).all()
    assert (g.aprojected[last]==g.aactual[last]).all() and (g.bprojected[last]==g.bactual[last]).all()
    print("coverage total,A valid,B valid,joint,projected,actual,both,drop,enter,neither,last,last pass",
          len(f),f.agood.sum(),f.bgood.sum(),len(g),p.sum(),q.sum(),(p&q).sum(),
          (p&~q).sum(),(~p&q).sum(),(~p&~q).sum(),last.sum(),(p&last).sum())
    for m,z,t in ((p&~q,g.aactual,g.bactual),(~p&q,g.aprojected,g.bprojected)):
        print("switch failures event,control,both",(m&~z&t).sum(),(m&z&~t).sum(),(m&~z&~t).sum())
    def show(b,key,title,annual=False,detail=False):
        if len(b):
            k,u,v = (b[col].to_numpy() for col in ("k","u","v"))
            x,y = (b[side+key].to_numpy() for side in ("a","b"))
            report(d,k,u,v,x,y,title+" "+key,annual=annual,detail=detail)
    for name,m in (("all",g.agood),("projected",p),("actual",q),("out",p&~q),("in",~p&q),
                   ("both",p&q),("neither",~p&~q),("last",last&p),
                   ("eventP",g.aprojected),("eventA",g.aactual)):
        h = g[m]
        for key in ("P","A","surprise","pre","part","after","go"):
            main = name in ("projected","actual","out","in")
            show(h,key,name,annual=main and key in ("after","go"),detail=main and key in ("after","go"))
    for key in ("after","go"):
        contrast(d,g,p,q,key,"pair")
        contrast(d,g,g.aprojected,g.aactual,key,"event")
        contrast(d,g,g.bprojected,g.bactual,key,"control")
    for name,m in (("up",g["dir"]>0),("down",g["dir"]<0),("earlier",~last)):
        for key in ("after","go"):
            show(g[p&m],key,name+"P")
            show(g[q&m],key,name+"A")
        contrast(d,g,p&m,q&m,"after",name)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
