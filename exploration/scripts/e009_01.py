"""E009. 正常连续交易中零笔相对单笔后的成交路径。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def minute_count(d,t):
    bars = d.minutes(t,extra=("count",))
    dates, codes = bars["count"].axes
    minute = dates.hour*60+dates.minute
    assert len(minute)==241 and (minute[1:121]==np.arange(570,690)).all()
    assert (minute[121:]==np.arange(780,900)).all()
    v,a,c = [bars[k].to_numpy(float) for k in ("volume","amount","count")]
    valid = (np.isfinite(c)&np.isfinite(v)&np.isfinite(a)&(c==np.rint(c))&(c<=v)
             &(((c==0)&(v==0)&(a==0))|((c>0)&(v>0)&(a>0))))
    return codes,np.where(valid,c,np.nan),minute


def centers(start=15):
    return np.concatenate([np.arange(base+start,base+106,10) for base in (1,121)])


def run(d):
    panel(d)
    days = d.eligible.index[2::5]
    lag = d.daily["amount"].astype(float).shift().rolling(20).median()
    pairs,missing = [],[]
    n0 = n1 = bad = cells = 0
    for no,t in enumerate(days):
        try:
            codes,c,minute = minute_count(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        mv = np.log(lag.loc[t,codes].to_numpy())
        for k in centers():
            bad += np.isnan(c[k-4:k+6]).sum()
            cells += 10*len(codes)
            hist = c[k-4:k].sum(axis=0)
            ok = (hist>0)&(c[k-1]>0)&np.isfinite(mv)
            zero,one = (np.where(ok&(c[k]==z))[0] for z in (0,1))
            n0 += len(zero)
            n1 += len(one)
            if not len(zero) or not len(one):
                continue
            x = abs(np.log(hist[zero,None]/hist[one]))/.30
            y = abs(mv[zero,None]-mv[one])/.50
            m,n = np.where((x<=1)&(y<=1))
            taken = set()
            for l in np.argsort((x+y)[m,n],kind="stable"):
                u,v = zero[m[l]],one[n[l]]
                if u in taken or v in taken:
                    continue
                taken.update([u,v])
                fut = c[k+1:k+6]
                pairs.append((t,codes[u],codes[v],minute[k],hist[u],hist[v],mv[u],mv[v],
                              fut[0,u],fut[0,v],fut[:,u].sum(),fut[:,v].sum()))
        if no==0 or (no+1)%60==0:
            print("days,events,controls,pairs",no+1,n0,n1,len(pairs),flush=True)
    print("missing",missing,"cells,bad",cells,bad,"n0,n1",n0,n1)
    q = pd.DataFrame(pairs,columns="t s b hh h0 h1 m0 m1 a0 a1 f0 f1".split())
    print("pairs, stocks, days",len(q),q.s.nunique(),q.b.nunique(),q.t.nunique(),
          "history",q[["h0","h1","m0","m1"]].mean().to_dict())
    for k in ("a","f"):
        p,g = q[k+"0"],q[k+"1"]
        print("own",k,p.count(),g.count(),p.mean(),g.mean())
        paired(q.t,q.s,p,g,k+" count",scale=1)
        if k=="a":
            paired(q.t,q.s,(p==0).where(p.notna()),(g==0).where(g.notna()),"next zero")
        else:
            for half,z in q.groupby(q.hh>=780):
                print("pm",half)
                paired(z.t,z.s,z.f0,z.f1,"5count",scale=1,annual=False)


if __name__=="__main__":
    run(load())
