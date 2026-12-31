"""E044 深入 1。提前到第五分钟首价定方向，仍测同一对相邻成交价。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e044_01 import START,clean,bp


def process(k,ids,m,out,audit):
    op,c,ok = clean(m)
    a = START+2
    idx = a[:,None]+np.arange(10)
    assert (idx[:,-1]//121==idx[:,0]//121).all()
    first = op[a]
    end,pre = c[a+4],op[a+4]
    nextopen,finish = op[a+5],c[a+9]
    count = m["count"][a+4]
    t = np.sign(end-first)
    h = np.sign(pre-first)
    ready = ok[idx[:,:5]].all(axis=1)
    valid = ready&(count>=2)
    full = ok[idx[:,5:]].all(axis=1)
    joint = valid&(t!=0)&(h!=0)
    sel = joint&full
    audit += [ready.size,ready.sum(),(ready&(t!=0)).sum(),(ready&(t!=0)&full).sum(),
              valid.sum(),(valid&(t!=0)).sum(),(valid&(h!=0)).sum(),joint.sum(),sel.sum(),
              (sel&(t==h)).sum(),(sel&(t!=h)).sum(),
              (valid&(t==0)&(h==0)&full).sum()]
    def compare(key,mask,sgn):
        ix = np.where(mask)
        stock = ids[ix[1]]
        x = sgn[ix]*bp(finish[ix],end[ix])
        y = sgn[ix]*bp(finish[ix],nextopen[ix])
        out.add("p"+key,k,stock,x,y)
        out.add("r"+key,k,stock,100.*(x<0),100.*(y<0))
        out.add("y"+key,k,stock,y)
        out.add("z"+key,k,stock,100.*(x-y < -1e-7),100.*(x-y > 1e-7))
    compare("off",ready&(t!=0)&full,t)
    compare("end",valid&(t!=0)&full,t)
    compare("pre",valid&(h!=0)&full,h)
    compare("endonly",valid&(t!=0)&(h==0)&full,t)
    compare("preonly",valid&(h!=0)&(t==0)&full,h)
    compare("jointend",sel,t)
    compare("jointpre",sel,h)
    compare("same",sel&(t==h),t)
    compare("flip",sel&(t!=h),t)
    ix = np.where(sel)
    out.add("change",k,ids[ix[1]],100.*(t[ix]!=h[ix]))
    row,j = ix
    z = bp(nextopen[ix],end[ix])
    x = bp(finish[ix],end[ix])
    y = bp(finish[ix],nextopen[ix])
    assert np.allclose(z,x-y,rtol=0,atol=1e-8)
    e,f = t[ix],h[ix]
    dr = lambda g: 100.*((g*x<0).astype(float)-(g*y<0).astype(float))
    dr1,dr2 = dr(e),dr(f)
    out.add("move",k,ids[j],e*z,f*z)
    out.add("reverse",k,ids[j],dr1,dr2)
    out.add("earlylate",k,ids[j],abs(bp(end[ix],first[ix])),abs(bp(pre[ix],first[ix])))
    for tag,mask in (("up",e>0),("down",e<0),("low",end[ix]<1000),
                     ("mid",(end[ix]>=1000)&(end[ix]<3000)),("high",end[ix]>=3000),
                     ("few",count[ix]<10),("many",count[ix]>=10),
                     ("am",a[row]<121),("pm",a[row]>121),("one",abs(end[ix]-first[ix])==1),
                     ("more",abs(end[ix]-first[ix])>=2)):
        out.add("move"+tag,k,ids[j[mask]],(e*z)[mask],(f*z)[mask])
        out.add("rev"+tag,k,ids[j[mask]],dr1[mask],dr2[mask])


def run(d):
    panel(d)
    dates = range(1,len(d.eligible),2)
    missing = []
    audit = np.zeros(12,np.int64)
    out = Book(d)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        process(k,ids,m,out,audit)
        if seq%150==0:
            print("read",seq,len(dates),audit[:4].tolist(),audit[7:11].tolist(),flush=True)
    print("days",len(dates),missing)
    print("counts total,ready,end,complete",audit[:4].tolist())
    print("counts multi,end,pre,joint",audit[4:8].tolist())
    print("counts joint seen,same,flip,flat",audit[8:].tolist())
    out.show(annual=tuple(out.records),detail=tuple(out.records))


if __name__=="__main__":
    run(load())
