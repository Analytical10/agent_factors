"""E047。同股同日相隔五分钟，分开比较笔数差和交易额差对应的分钟价幅。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid,cents
from .e044_01 import clean,START


def fields(m,k):
    o,c,ok = clean(m)
    h,l = (cents(m[f])[0] for f in ("high","low"))
    amount,num,vol = (m[z] for z in ("amount","count","volume"))
    width = 10000*np.log(np.where(ok,h,1)/np.where(ok,l,1))
    body = 10000*np.log(np.where(ok,c,1)/np.where(ok,o,1))
    movement = np.where(ok,body,0.)
    n = ok.sum(axis=1,keepdims=True)-ok.astype(int)
    outside = np.where(n>=150,(movement.sum(axis=1,keepdims=True)-movement)/np.maximum(n,1),np.nan)
    v = np.divide(100*amount,vol,out=np.zeros_like(vol),where=ok)
    avg = ok&(v<=h+.02)&(v>=l-.02)
    data = {"range":width,"body":abs(body),"left":width-abs(body),"ticks":h-l,
            "multi":100.*(h>l),"move":100.*(o!=c),"n":num,"cash":amount/1e4,
            "vol":vol/1e4,"unit":np.divide(amount,num,out=np.zeros_like(vol),where=ok),
            "price":o/100,"outside":abs(outside)}
    return ok,avg,data


def masks(valid,n,a,i,j):
    present = valid[i]&valid[j]
    active = present&(n[i]>=5)&(n[j]>=5)
    # 两组都用较大值对较小值之比，范围互斥。
    def size(x):
        return np.maximum(x[i],x[j])/np.where(active,np.minimum(x[i],x[j]),1.)
    nr,ar = size(n),size(a)
    N = active&(nr>=2)&(nr<=4)&(ar<=1.10)
    A = active&(ar>=2)&(ar<=4)&(nr<=1.10)
    assert not (N&A).any()
    return present,active,N,A


def compare(m,k,ids,out,tally):
    ok,avg,f = fields(m,k)
    i = START+((k//3)%5)
    j = i+5
    assert np.unique(np.r_[i,j]).size==40 and (i//121==j//121).all()
    n,a = f["n"],m["amount"]
    both,active,N,A = masks(ok,n,a,i,j)
    tally += [both.size,both.sum(),active.sum(),N.sum(),A.sum(),(N&avg[i]&avg[j]).sum(),
              (A&avg[i]&avg[j]).sum()]
    for tag,mask,ref in (("N",N,n),("A",A,a)):
        row,col = np.where(mask)
        first = i[row]
        last = j[row]
        early = ref[first,col]>ref[last,col]
        hi,lo = np.where(early,first,last),np.where(early,last,first)
        def add(label,key,take=None):
            x,y = f[key][hi,col],f[key][lo,col]
            use = np.isfinite(x+y)
            if take is not None:
                use &= take
            out.add(tag+label+key,k,ids[col[use]],x[use],y[use])
        for key in f:
            add("",key)
        out.add(tag+"first",k,ids[col],100.*early)
        out.add(tag+"ratio",k,ids[col],ref[hi,col]/ref[lo,col])
        cheap = .5*(f["price"][hi,col]+f["price"][lo,col])
        live = avg[hi,col]&avg[lo,col]
        count = np.minimum(n[hi,col],n[lo,col])
        for label,keep in (("first",early),("last",~early),("am",hi<121),("pm",hi>=121),
                           ("low",cheap<10),("mid",(cheap>=10)&(cheap<30)),("high",cheap>=30),
                           ("five",hi%5==1),("off",hi%5!=1),("few",count<20),("many",count>=20),
                           ("valid",live)):
            for measure in ("range","body"):
                add(label,measure,keep)


def run(d):
    panel(d)
    dates = range(0,len(d.eligible),3)
    book = Book(d)
    tally = np.zeros(7,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        compare(m,k,ids,book,tally)
        if seq%100==0:
            print("read",seq,len(dates),tally[:5].tolist(),flush=True)
    print("days",len(dates),missing)
    print("pair,valid,active,N,A",tally[:5].tolist())
    print("avg valid N,A",tally[5:].tolist())
    annual = tuple(book.records)
    detail = [tag+k for tag in ("N","A") for k in ("range","body","left","move","multi",
              "firstrange","lastrange","lowrange","highrange","manyrange","manybody")]
    book.show(annual=annual,detail=detail)


if __name__=="__main__":
    run(load())
