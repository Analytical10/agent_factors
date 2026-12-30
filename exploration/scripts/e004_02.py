"""E004 深入 1. 同股历史对照。时间锚为后发生的一端。"""
import numpy as np
from exploration.data import load
from .e004_01 import inputs
from .e002_01 import relative
from .paired import panel,paired


def run(d):
    panel(d)
    a,b,fs = inputs(d)
    hi,lo = [d.daily[k].astype(float) for k in ("high","low")]
    amp = np.log(hi/lo)
    fs.append((np.log(amp.shift().rolling(5).mean().to_numpy()),.15))
    fs.append((np.log(d.daily["raw_close"].to_numpy(float)),.25))
    used = np.zeros(a.shape,bool)
    rows = []
    for i in range(0,len(a),2):
        for m,n,label in ((a,b,1),(b,a,0)):
            past = np.arange(i-22,max(-1,i-121),-2)
            if not len(past):
                continue
            j = np.flatnonzero(m[i])
            if not len(j):
                continue
            ix = np.ix_(past,j)
            loss = np.where(n[ix]&~used[ix],0.,np.inf)
            for f,w in fs:
                x = abs(f[ix]-f[i,j])/w
                loss += np.where(x<=1,x,np.inf)
            col = np.where(np.isfinite(loss.min(axis=0)))[0]
            k = past[loss.argmin(axis=0)[col]]
            chosen = j[col]
            rows.extend((i,r,s,label) for r,s in zip(k,chosen))
            used[k,chosen] = True
            used[i,chosen] = True
    current,prev,j,short_later = np.asarray(rows,dtype=int).T
    assert used.sum()==2*len(j)
    sh = np.where(short_later,current,prev)
    lg = np.where(short_later,prev,current)
    days,codes = d.eligible.axes
    print("short/long dates",len(np.unique(sh)),len(np.unique(lg)),"pairs,stocks,anchor,lag",
          len(j),len(np.unique(j)),len(np.unique(current)),np.median(current-prev))
    print("short minus long covariates",[(x[sh,j]-x[lg,j]).mean() for x,_ in fs])
    for key,x in [("range",amp*10000),("amount",relative(d.daily["amount"])*100)]:
        peers = x.notna().sum(axis=1)-1
        net = x-(x.rsub(x.sum(axis=1),axis=0)).div(peers,axis=0)
        y = net.shift(-1).to_numpy()
        u,v = y[sh,j],y[lg,j]
        print(key,"own",np.isfinite(u).sum(),np.isfinite(v).sum(),np.nanmean(u),np.nanmean(v))
        paired(days[current],codes[j],u,v,key,scale=1)
        for flag in (0,1):
            sel = short_later==flag
            ok = sel & np.isfinite(u)&np.isfinite(v)
            print("short_later",flag,sel.sum(),ok.sum(),np.mean(u[ok]),np.mean(v[ok]),(u-v)[ok].mean())


if __name__=="__main__":
    run(load(raw=True))
