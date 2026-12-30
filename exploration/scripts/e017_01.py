"""E017. 行业内孤立大变动后，其他同行的次日振幅和成交。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,paired
from .e002_01 import relative


def signal(returns,sectors):
    result = np.zeros(len(returns),np.int8)
    for name in pd.unique(sectors[pd.notna(sectors)]):
        j = np.flatnonzero((sectors==name)&np.isfinite(returns))
        if len(j)<10:
            continue
        r = abs(returns[j])
        if r.max()<.04:
            result[j] = -1
        elif r.max()>=.06 and (r>=.04).sum()==1:
            result[j[r<.04]] = 1
    return result


def match(d,offset=0):
    days,codes = d.eligible.axes
    h = d.daily
    r = np.log(h["close"].astype(float)/h["preclose"]).where(d.eligible.shift(fill_value=False))
    R = np.log(h["high"].astype(float)/h["low"])
    A = R.shift().rolling(20).mean()
    L = relative(h["amount"])
    industry = h["industry"].to_numpy()
    fs = [(np.log(A.where(A>0).to_numpy()),.15),(np.log(R.where(R>0).to_numpy()),.20),
          (r.to_numpy(),.008),(L.to_numpy(),.35)]
    triples = []
    n = [0,0]
    for i in range(20+offset,len(days),2):
        label = signal(fs[2][0][i],industry[i])
        valid = np.logical_and.reduce([np.isfinite(x[i]) for x,_ in fs])
        a,b = np.flatnonzero(valid&(label==1)),np.flatnonzero(valid&(label==-1))
        n[0]+=len(a)
        n[1]+=len(b)
        cost = np.zeros((len(a),len(b)))
        for x,w in fs:
            z = abs(x[i,a,None]-x[i,b])/w
            cost += np.where(z<=1,z,np.inf)
        u,v = np.where(np.isfinite(cost))
        taken = set()
        for k in np.argsort(cost[u,v],kind="stable"):
            x,y = a[u[k]],b[v[k]]
            if x in taken or y in taken:
                continue
            triples.append((i,x,y))
            taken.update([x,y])
    i,a,b = np.asarray(triples,dtype=int).T
    print("n",n,"pairs",len(i),codes[a].nunique(),codes[b].nunique(),days[i].nunique(),
          "industry day",len(set(zip(i,industry[i,a]))),"last",sum(i==len(days)-1))
    print("balance",[(float((x[i,a]-x[i,b]).mean()),float(abs(x[i,a]-x[i,b]).mean())) for x,_ in fs])
    return i,a,b,R,A,L,industry


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    i,a,b,R,A,L,sector = match(d)
    for key,z,scale in (("range",R,10000),("amount",L,100)):
        y = z.shift(-1).to_numpy()
        x0,x1 = y[i,a]*scale,y[i,b]*scale
        ok = np.isfinite(x0)&np.isfinite(x1)
        print("own",np.isfinite(x0).sum(),np.isfinite(x1).sum(),np.nanmean(x0),np.nanmean(x1),
              "ctrl stocks",codes[b[ok]].nunique())
        paired(days[i],codes[a],x0,x1,key,scale=1)
        q = pd.DataFrame({"t":days[i[ok]],"sec":sector[i[ok],a[ok]],"d":(x0-x1)[ok]})
        clusters = q.groupby(["t","sec"]).d.mean()
        z = q.groupby("sec").d.agg(["sum","size","mean"])
        loo = (q.d.sum()-z["sum"])/(len(q)-z["size"])
        print("sector day mean/n",clusters.mean(),len(clusters),"sectors pos/n,loo",
              (z["mean"]>0).sum(),len(z),loo.min(),loo.max())
        # 同一批完整对，确认 T 日是否已经有差异
        cur = (R if key=="range" else L).to_numpy()
        u,v = cur[i,a][ok]*scale,cur[i,b][ok]*scale
        print("current",u.mean(),v.mean(),(u-v).mean(),"delta",((x0-x1)[ok]-(u-v)).mean())


if __name__=="__main__":
    run(load(industry=True))
