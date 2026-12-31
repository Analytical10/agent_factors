"""E037. 末价相同的分钟里，成交和成交价格范围能区分多少种情况。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count,Book


def values(m):
    p,o,h,l = [cents(m[z]) for z in ("close","open","high","low")]
    valid = p[1]&o[1]&h[1]&l[1]&(l[0]<=np.minimum(p[0],o[0]))&(h[0]>=np.maximum(p[0],o[0]))
    pos,zero = valid_count(m["volume"],m["amount"],m["count"])
    return p[0],p[1],h[0]-l[0],valid,pos,zero


def sample(d,k,ids,m,out,audit):
    p,prec,spread,ohlc,pos,zero = values(m)
    # 每四分钟两次独立的两分钟比较，午后只用前 116 分钟。
    j = np.r_[2:121:2,122:237:2]
    n = m["count"][j]
    y = p[j-1]
    valid = pos[j-1]&prec[j-1]&prec[j]&(zero[j]|(pos[j]&ohlc[j]))
    dist = abs(p[j]-y)
    s = spread[j]
    traded = valid&pos[j]
    equal = valid&(dist==0)
    flat = equal&traded
    one = traded&(dist==1)
    moving = s>=1
    audit += np.array([valid.size,valid.sum(),traded.sum(),(valid&zero[j]).sum(),
                       equal.sum(),flat.sum(),(equal&zero[j]).sum(),one.sum(),
                       (flat&moving).sum(),(flat&(s>=2)).sum(),(flat&moving&(n==1)).sum(),
                       (pos[j]&~ohlc[j]).sum(),(valid&zero[j]&(dist!=0)).sum()],np.int64)
    def add(key,mask,x,b=None):
        ix = np.nonzero(mask)
        out.add(key,k,ids[ix[1]],x[ix],None if b is None else b[ix])
    add("untraded",equal,100*zero[j])
    add("hidden",flat,100*moving)
    add("wide",flat,100*(s>=2))
    add("changed",one,100*moving)
    for title,mask in (("am",j[:,None]<=120),("pm",j[:,None]>120),
                       ("under10",y<1000),("from10",(y>=1000)&(y<3000)),("from30",y>=3000),
                       ("count1",n==1),("count2",(n>=2)&(n<10)),("count10",n>=10)):
        add(title,flat&mask,100*moving)
    event = flat[::2]&one[1::2]
    inverse = flat[1::2]&one[::2]
    possible = event|inverse
    select = possible&(np.maximum(n[::2],n[1::2])<=1.25*np.minimum(n[::2],n[1::2]))
    def order(u):
        return np.where(event,u[::2],u[1::2]),np.where(event,u[1::2],u[::2])
    a,b = order(s)
    ca,cb = order(n)
    add("loose",possible,100*(a>=1),100*(b>=1))
    add("tight",select,100*(a>=1),100*(b>=1))
    add("tight2",select,100*(a>=2),100*(b>=2))
    add("range",select,a,b)
    add("counts",select,ca,cb)
    add("earlier",select&event,100*(a>=1),100*(b>=1))
    add("later",select&inverse,100*(a>=1),100*(b>=1))
    add("many",select&(ca>=10)&(cb>=10),100*(a>=1),100*(b>=1))


def run(d):
    panel(d)
    b = Book(d)
    audit = np.zeros(13,np.int64)
    missing = []
    days = list(range(0,len(d.eligible),5))
    for t,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        sample(d,k,ids,m,b,audit)
        if t%60==0:
            print("read",t,len(days),audit.tolist(),flush=True)
    print("dates",len(days),"missing",missing)
    print("columns candidate valid traded zero equal flat equal_zero one flat_range flat_two single_range bad_ohlc zero_move")
    print("audit",audit.tolist())
    assert audit[1]==audit[2]+audit[3] and audit[4]==audit[5]+audit[6]
    b.show(annual=("untraded","hidden","wide","changed","tight","tight2","many"),
           detail=("untraded","hidden","wide","tight","tight2","range","many"))


if __name__=="__main__":
    run(load())
