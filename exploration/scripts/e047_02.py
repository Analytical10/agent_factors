"""E047 深入 1。同钟点参照股也取同一时序，区分个股与共同振幅。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e044_01 import START,clean
from .e047_01 import fields,masks


def common(active,group,need):
    nr,nc = active.shape
    group = np.broadcast_to(group,active.shape)
    use = active&(group>=0)
    bins = group+np.arange(nr)[:,None]*(1+group.max(initial=0))
    idx = bins[use]
    n = np.bincount(idx)[idx]-1
    count = np.zeros_like(group)
    count[use] = n
    def other(x):
        y = np.full(active.shape,np.nan)
        own = x[use]
        s = np.bincount(idx,weights=own)[idx]-own
        y[use] = np.where(n>=need,s/np.maximum(n,1),np.nan)
        return y
    return count,other


def compare(m,k,ids,out,tally,ind):
    ok,avg,f = fields(m,k)
    i = START+((k//3)%5)
    j = i+5
    n,a = f["n"],m["amount"]
    both,active,N,A = masks(ok,n,a,i,j)
    tally += [both.size,both.sum(),active.sum(),N.sum(),A.sum(),(N&avg[i]&avg[j]).sum(),
              (A&avg[i]&avg[j]).sum()]
    op,cl,_ = clean(m)
    signed = 10000*np.log(np.where(ok,cl,1)/np.where(ok,op,1))
    price = .5*(f["price"][i]+f["price"][j])
    money = (price>=10).astype(int)+(price>=30)
    side = np.minimum(n[i],n[j])>=20
    raw = {z:f[z][i]-f[z][j] for z in ("range","body","left")}
    for mode,group,need in (("all",np.zeros(len(ids),int),150),
                            ("band",money,30),("ind",ind,10)):
        count,other = common(active,group,need)
        background = {z:other(x) for z,x in raw.items()}
        residual = abs(signed[i]-other(signed[i]))-abs(signed[j]-other(signed[j]))
        for tag,mask,ref in (("N",N,n),("A",A,a)):
            name = tag+mode
            t = np.where(mask)
            sig = np.sign(ref[i]-ref[j])[t]
            stocks = ids[t[1]]
            good = np.isfinite(residual[t])
            assert np.all((count[t]>=need)==good) and np.all(abs(sig)==1)
            out.add(name+"share",k,stocks,100.*good)
            out.add(name+"size",k,stocks[good],count[t][good])
            def record(s,x,y,take=good):
                out.add(name+s,k,stocks[take],sig[take]*x[t][take],sig[take]*y[t][take])
            for z,x in raw.items():
                record(z,x,background[z])
            # 先去同行有向变化再取绝对值，单列，不能和去除同行绝对幅度混用。
            out.add(name+"resid",k,stocks[good],sig[good]*residual[t][good])
            if mode=="all":
                for z in ("range","body"):
                    out.add(tag+"base"+z,k,stocks,sig*raw[z][t])
            if mode!="ind":
                continue
            for label,c in (("cheap",price<10),("rest",price>=10),("many",side),
                            ("few",~side),("first",ref[i]>ref[j]),("last",ref[i]<ref[j])):
                for z in ("range","body"):
                    record(label+z,raw[z],background[z],good&c[t])


def run(d):
    panel(d)
    dates = range(1,len(d.eligible),3)
    book = Book(d)
    tally = np.zeros(7,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        codes,_ = pd.factorize(d.daily["industry"].iloc[k,ids])
        compare(m,k,ids,book,tally,codes)
        if seq%100==0:
            print("read",seq,len(dates),tally[:5].tolist(),flush=True)
    print("days",len(dates),missing)
    print("pair,valid,active,N,A",tally[:5].tolist())
    print("avg valid N,A",tally[5:].tolist())
    detail = [k for k in book.records if k.endswith(("range","body","left","resid"))]
    book.show(annual=tuple(book.records),detail=detail)


if __name__=="__main__":
    run(load(industry=True))
