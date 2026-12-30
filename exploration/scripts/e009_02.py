"""E009 深入 1. 非整五分对照和触发前更早十分钟的负对照。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e009_01 import minute_count


def run(d):
    panel(d)
    days = d.eligible.index[np.arange(len(d.eligible))%5!=2]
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
        for k in [base+j for base in (1,121) for j in range(18,99,20)]:
            bad += np.isnan(c[k-14:k+6]).sum()
            cells += 20*len(codes)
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
                past = c[k-14:k-4]
                pairs.append((t,codes[u],codes[v],minute[k],hist[u],hist[v],mv[u],mv[v],
                              fut[0,u],fut[0,v],fut[:,u].sum(),fut[:,v].sum(),past[:,u].sum()/2,past[:,v].sum()/2))
        if no==0 or (no+1)%180==0:
            print("days,events,controls,pairs",no+1,n0,n1,len(pairs),flush=True)
    print("missing",missing,"cells,bad",cells,bad,"n0,n1",n0,n1)
    q = pd.DataFrame(pairs,columns="t s b hh h0 h1 m0 m1 a0 a1 f0 f1 p0 p1".split())
    print("pairs, stocks, days",len(q),q.s.nunique(),q.b.nunique(),q.t.nunique(),
          "history",q[["h0","h1","m0","m1"]].mean().to_dict())

    for key in ("p","f"):
        x,y = q[key+"0"],q[key+"1"]
        print("own",key,x.count(),y.count(),x.mean(),y.mean())
        paired(q.t,q.s,x,y,key,scale=1)
    paired(q.t,q.s,q.f0-q.p0,q.f1-q.p1,"adjusted",scale=1)
    paired(q.t,q.s,(q.a0==0).where(q.a0.notna()),(q.a1==0).where(q.a1.notna()),"next zero")


if __name__=="__main__":
    run(load())
