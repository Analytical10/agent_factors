"""E037 深入 1. 平价分钟中非末价成交数量的保守界限。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import logbp
from .minute_compare import Book,grid,cents
from .e037_01 import values


def market(d):
    C = d.daily["close"]
    r = logbp(C,C.shift()).to_numpy()
    ok = np.isfinite(r)
    n = ok.sum(axis=1,keepdims=True)-ok
    total = np.nansum(r,axis=1,keepdims=True)-np.where(ok,r,0.)
    return np.where(n>=150,abs(total)/np.maximum(n,1),np.nan)


def sample(d,k,ids,m,other,out,audit):
    p,prec,s,valid,pos,zero = values(m)
    j = np.r_[3:120:2,123:238:2]
    x = p[j]
    high,low = (cents(m[z])[0][j] for z in ("high","low"))
    v,a,n = [m[z][j] for z in ("volume","amount","count")]
    w = np.divide(100*a,v,out=np.full_like(a,np.nan),where=v>0)
    good = pos[j-1]&prec[j-1]&valid[j]&pos[j]
    flat = good&(x==p[j-1])
    one = good&(abs(x-p[j-1])==1)
    high_low = (w>=low-.02)&(w<=high+.02)&np.isfinite(w)
    consistent = high_low&(v==np.rint(v))
    q = flat&consistent
    width = np.where(w>x,high-x,x-low)
    floor = np.divide(np.maximum(0,abs(w-x)-.02),width,
                      out=np.zeros_like(w),where=width>0)
    assert (floor[q]>=0).all() and (floor[q]<=1+1e-8).all()
    audit += np.array([good.size,good.sum(),flat.sum(),q.sum(),(flat&~high_low).sum(),
        (flat&(v!=np.rint(v))).sum(),(q&(s[j]>0)).sum(),(q&(floor>=.1)).sum(),
        (q&(s[j]==0)).sum(),(flat&(s[j]==0)&~high_low).sum(),one.sum(),
        (one&consistent).sum(),(q&(n==1)&(s[j]>0)).sum()],np.int64)
    def add(key,mask,z):
        ix = np.nonzero(mask)
        out.add(key,k,ids[ix[1]],z[ix]*100.)
    add("span",q,s[j]>0)
    add("support",q,floor>=.10)
    add("avg",q,floor)
    add("cent",q&(s[j]==1),floor>=.10)
    add("multicent",q&(s[j]>=2),floor>=.10)
    add("flatPrice",q&(s[j]==0),floor>=.10)
    add("vw",q,abs(w-x)>=.25)
    add("one",one&consistent,floor>=.10)
    for lab,sel in (("am",j[:,None]<=120),("pm",j[:,None]>120),("count1",n==1),
                    ("count2",(n>=2)&(n<10)),("count10",n>=10),
                    ("under10",x<1000),("from10",(x>=1000)&(x<3000)),("from30",x>=3000),
                    ("quiet",other[None,:]<=30),("broad",other[None,:]>=100)):
        add(lab,q&sel,floor>=.10)


def run(d):
    panel(d)
    b = Book(d)
    other = market(d)
    audit = np.zeros(13,np.int64)
    missing = []
    days = list(range(2,len(d.eligible),5))
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        sample(d,k,ids,m,other[k,ids],b,audit)
        if t%60==0:
            print("read",t,len(days),audit.tolist(),flush=True)
    print("dates",len(days),"missing",missing)
    print("candidate good flat clean w_bad frac_v span floor10 fixed fixed_bad one one_clean single_span")
    print("audit",audit.tolist())
    b.show(annual=("span","support","avg","cent","multicent","vw","one","quiet","broad"),
           detail=("span","support","avg","vw","quiet","broad"))


if __name__=="__main__":
    run(load())
