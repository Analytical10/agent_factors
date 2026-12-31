"""E044。同一五分钟事件的两种后段起点，分解普通分钟边界的影响。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count,Book


START = np.r_[11:111:10,131:231:10]
assert len(START)==20 and len(np.unique(START[:,None]+np.arange(10)))==200


def clean(m):
    (o,vo),(c,vc),(hi,vh),(lo,vl) = [cents(m[a]) for a in ("open","close","high","low")]
    v,a,n = (m[f] for f in ("volume","amount","count"))
    pos,_ = valid_count(v,a,n)
    ok = vo&vc&vh&vl&pos&(v==np.rint(v))
    ok &= (hi>=np.maximum(o,c))&(lo<=np.minimum(o,c))&((n>1)|(hi==lo))
    return o,c,ok


def bp(x,y):
    return 10000*np.log(x/y)


def process(k,ids,m,out,audit):
    op,c,valid = clean(m)
    t = START[:,None]+np.arange(10)
    ready = valid[t[:,:5]].all(axis=1)
    seen = valid[t[:,5:]].all(axis=1)
    a,b = op[START],c[START+4]
    first,last = op[START+5],c[START+9]
    s = np.sign(b-a)
    movement = np.where(ready,bp(np.where(ready,b,1),np.where(ready,a,1)),0.)
    outside = (movement.sum(axis=1,keepdims=True)-movement)
    n = ready.sum(axis=1,keepdims=True)-ready.astype(int)
    outside = np.where(n>=150,outside/np.maximum(n,1),np.nan)
    event = ready&(s!=0)
    both = event&seen
    one = event&valid[START+5]
    counts = m["count"][START+4]
    rep = np.where(event)
    out.add("before",k,ids[rep[1]],abs(movement[rep]))
    out.add("seen",k,ids[rep[1]],100.*seen[rep])
    short = np.where(one)
    out.add("early",k,ids[short[1]],s[short]*bp(first[short],b[short]))
    audit += [ready.size,ready.sum(),(ready&~event).sum(),event.sum(),one.sum(),both.sum(),
              (both&(s>0)).sum(),(both&(s<0)).sum(),(both&(b==first)).sum(),
              (both&(abs(b-first)==1)).sum(),(both&(abs(b-first)>1)).sum()]
    row,j = np.where(both)
    ix = (row,j)
    x,y = s[ix]*bp(last[ix],b[ix]),s[ix]*bp(last[ix],first[ix])
    z = s[ix]*bp(first[ix],b[ix])
    assert np.allclose(x-y,z,rtol=0,atol=1e-8)
    out.add("past",k,ids[j],abs(movement[ix]))
    out.add("first",k,ids[j],100.*(z<0),100.*(z>0))
    out.add("tick",k,ids[j],s[ix]*(last[ix]-b[ix]),s[ix]*(last[ix]-first[ix]))
    out.add("rise",k,ids[j],100.*(x>0),100.*(y>0))
    out.add("flat",k,ids[j],100.*(x==0),100.*(y==0))
    out.add("size",k,ids[j],abs(x),abs(y))
    masks = {"all":np.ones(len(j),bool),"up":s[ix]>0,"down":s[ix]<0,
             "am":START[row]<121,"pm":START[row]>121,
             "low":b[ix]<1000,"mid":(b[ix]>=1000)&(b[ix]<3000),"high":b[ix]>=3000,
             "few":counts[ix]<10,"many":counts[ix]>=10,
             "calm":abs(outside[ix])<=3,"active":abs(outside[ix])>=15,
             "oneTick":abs(b[ix]-a[ix])==1,"more":abs(b[ix]-a[ix])>=2}
    for key,mk in masks.items():
        ii = ids[j[mk]]
        out.add(key,k,ii,x[mk],y[mk])
        out.add("rev"+key,k,ii,100.*(x[mk]<0),100.*(y[mk]<0))
        if key in ("all","up","down","low","mid","high","oneTick","more","active","calm"):
            out.add("left"+key,k,ii,y[mk])


def run(d):
    panel(d)
    out = Book(d)
    audit = np.zeros(11,np.int64)
    missing = []
    dates = range(0,len(d.eligible),2)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        process(k,ids,m,out,audit)
        if seq%150==0:
            print("read",seq,len(dates),audit.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally total,past,flat,event,early,full,up,down,same,one,more",audit.tolist())
    annual = ["before","seen","early","past","first","tick","rise","flat","size"]
    annual += [k for k in out.records if k not in annual]
    out.show(annual=annual,detail=annual)


if __name__=="__main__":
    run(load())
