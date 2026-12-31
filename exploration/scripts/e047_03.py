"""E047 深入 2。以相邻成交包住目标分钟，同对同业核对测量端点。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e044_01 import START,clean
from .e047_01 import masks
from .e047_02 import common


def distance(x,y):
    return 10000*abs(np.log(np.where(x>0,x,1)/np.where(y>0,y,1)))


def compare(m,k,ids,out,tally,ind):
    o,c,ok = clean(m)
    i = START+((k//3)%5)
    j = i+5
    around = np.r_[i-1,i,i+1,j-1,j,j+1]
    assert np.unique(around).size==120 and (i//121==(j+1)//121).all()
    assert (i//121==(i-1)//121).all() and i.min()>1 and (j+1).max()<238
    n,a = m["count"],m["amount"]
    both,active,N,A = masks(ok,n,a,i,j)
    full = active&ok[i-1]&ok[i+1]&ok[j-1]&ok[j+1]
    deep = np.minimum.reduce([n[i-1],n[i+1],n[j-1],n[j+1]])>=20
    count,other = common(full,ind,10)
    complete = count>=10
    assert np.all(~complete|full)
    tally += [both.size,both.sum(),active.sum(),full.sum(),complete.sum(),N.sum(),A.sum()]
    price = (o[i]+o[j])/200
    def at(t):
        keep = distance(c[t],o[t])
        out = distance(o[t+1],c[t-1])
        return {"inner":keep,"outer":out,"change":out-keep,
                "start":distance(c[t],c[t-1]),"end":distance(o[t+1],o[t]),
                "prior":distance(c[t-1],o[t-1]),"next":distance(c[t+1],o[t+1]),
                "enter":distance(o[t],c[t-1]),"exit":distance(o[t+1],c[t])}
    x,y = at(i),at(j)
    gap = {z:x[z]-y[z] for z in x}
    b = {z:other(q) for z,q in gap.items()}
    for tag,mask,ref in (("N",N,n),("A",A,a)):
        base = np.where(mask)
        stocks = ids[base[1]]
        side = np.sign(ref[i]-ref[j])[base]
        assert (abs(side)==1).all()
        seen = complete[base]
        out.add(tag+"base",k,stocks,side*gap["inner"][base])
        out.add(tag+"available",k,stocks,100.*full[base])
        out.add(tag+"peer",k,stocks,100.*seen)
        out.add(tag+"seen",k,stocks[full[base]],side[full[base]]*gap["outer"][base][full[base]])
        def measure(prefix,key,take):
            val = side[take]
            out.add(tag+prefix+key,k,stocks[take],val*gap[key][base][take],val*b[key][base][take])
        for key in gap:
            measure("",key,seen)
        for label,cut in (("dense",deep),("thin",~deep),("low",price<10),("high",price>=10),
                          ("many",np.minimum(n[i],n[j])>=20),("few",np.minimum(n[i],n[j])<20)):
            for z in ("inner","outer","change"):
                measure(label,z,seen&cut[base])

def run(d):
    panel(d)
    dates = range(2,len(d.eligible),3)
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
    print("pair,valid,active,full,peer,N,A",tally.tolist())
    detail = [k for k in book.records if k.endswith(("inner","outer","change","prior","next"))]
    book.show(annual=tuple(book.records),detail=detail)


if __name__=="__main__":
    run(load(industry=True))
