"""E012. 次交易日同一时段的局部成交额峰值是否复现。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel


def slices(d,t):
    bars = d.minutes(t)
    a = bars["amount"]
    tm = a.index.hour*60+a.index.minute
    assert len(tm)==241 and (tm[1:121]==np.arange(570,690)).all()
    assert (tm[121:]==np.arange(780,900)).all()
    ix = np.r_[16:106,136:226]
    y = a.reindex(columns=d.eligible.columns).to_numpy(float)[ix]
    five = y.reshape(12,3,5,-1).sum(axis=2)
    total = five.sum(axis=1)
    valid = np.isfinite(five).all(axis=1)&(five>0).all(axis=1)
    amount = np.where(valid,total,np.nan)
    return five[:,1,:]/amount,np.log(amount)


def pair_at_time(p,volume,lag):
    active = np.isfinite(lag)
    a = np.flatnonzero((p>=.55)&active)
    b = np.flatnonzero((abs(p-1/3)<=.04)&active)
    x = abs(lag[a,None]-lag[b])/.25
    y = abs(volume[a,None]-volume[b])/.25
    m,n = np.where((x<=1)&(y<=1))
    used = set()
    result = []
    for k in np.argsort((x+y)[m,n],kind="stable"):
        u,v = a[m[k]],b[n[k]]
        if u in used or v in used:
            continue
        used.update((u,v))
        result.append((u,v))
    return len(a),len(b),result


def run(d):
    panel(d)
    days,stocks = d.eligible.axes
    lag = np.log(d.daily["amount"].astype(float).shift().rolling(20).median().to_numpy())
    rows,missing = [],[]
    n0 = n1 = 0
    for i in range(20,len(days),2):
        t = days[i]
        try:
            frac,vol = slices(d,t)
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        pairs = []
        for k in range(12):
            a,b,ps = pair_at_time(frac[k],vol[k],lag[i])
            n0 += a
            n1 += b
            pairs.extend((k,u,v) for u,v in ps)
        if not pairs:
            continue
        future = np.full_like(frac,np.nan)
        if i+1<len(days):
            try:
                future,_ = slices(d,days[i+1])
            except FileNotFoundError:
                missing.append(str(days[i+1].date()))
        k,u,v = np.asarray(pairs,dtype=int).T
        rows.append(pd.DataFrame({"t":t,"s":stocks[u],"b":stocks[v],"k":k,
                    "a0":frac[k,u],"b0":frac[k,v],"mv":lag[i,u]-lag[i,v],
                    "turn":vol[k,u]-vol[k,v],"x":future[k,u],"y":future[k,v]}))
        if i==20 or i%200==0:
            print(i,t.date(),n0,n1,sum(map(len,rows)),flush=True)
    print("missing",missing,"candidates",n0,n1)
    f = pd.concat(rows,ignore_index=True)
    print("selected",len(f),f.t.nunique(),f.s.nunique(),f.b.nunique(),"last",(f.t==days[-1]).sum())
    print("T",f[["a0","b0","mv","turn"]].mean().to_dict())
    print("own",f.x.count(),f.y.count(),f.x.mean(),f.y.mean(),
          "recurrence",(f.x.dropna()>=.55).mean(),(f.y.dropna()>=.55).mean())
    q = f.dropna()
    print("joint",len(q),q.s.nunique(),q.b.nunique(),q.t.nunique())
    paired(q.t,q.s,q.x,q.y,"share")
    paired(q.t,q.s,q.x>=.55,q.y>=.55,"recur")
    for pm,z in q.groupby(q.k>=6):
        print("pm",pm,len(z),z.t.nunique(),z.s.nunique(),100*(z.x-z.y).mean(),
              100*((z.x>=.55).mean()-(z.y>=.55).mean()))


if __name__=="__main__":
    run(load())
