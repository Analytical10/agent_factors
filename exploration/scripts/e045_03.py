"""E045 深入 2。首次触及分钟内上侧与下侧末价确认，按时点和触线形态配对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,valid_count,Book
from .event_paths import report,fmt
from .e045_01 import days,active,extremes
from .e045_02 import first,MISSING


def choose(tag,k,ids,up,down,fields,exact,attrs,frames,tally):
    if not len(up) or not len(down):
        return
    y = np.ones((len(up),len(down)),bool)
    for q in exact:
        y &= q[up,None]==q[down]
    distance = np.zeros_like(y,float)
    for z,limit in fields:
        r = abs(z[up,None]-z[down])/limit
        y &= r<=1
        distance += r
    a,b = np.where(y)
    if len(a)==0:
        return
    tally += [len(a),len(np.unique(a)),len(np.unique(b))]
    used = np.zeros(len(ids),bool)
    take = []
    for n in np.argsort(distance[a,b],kind="stable"):
        x,z = up[a[n]],down[b[n]]
        if not used[x] and not used[z]:
            used[x]=used[z]=True
            take.append(n)
    u,v = up[a[take]],down[b[take]]
    g = {"k":k,"u":ids[u],"v":ids[v]}
    for name,z in attrs.items():
        g["a"+name],g["b"+name] = z[u],z[v]
    frames[tag].append(pd.DataFrame(g))


def collect(k,ids,m,f,out,frames,tally,filters):
    op,h,l,c,ok = (z[k,ids] for z in f)
    full,pos,o,cl,hi,lo = active(m)
    mo,mh,ml,mc,_,_,_,_ = extremes(pos,o,cl,hi,lo)
    b = ok&full
    same = b&(mo==op)&(mc==c)&(h==mh)&(l==ml)
    up = (101*op+99)//100
    dn = 99*op//100
    u = first(pos&(hi>=up))
    v = first(pos&(lo<=dn))
    left,right = same&(u<MISSING),same&(v<MISSING)
    j = np.minimum(u,v)
    sel = same&(j<MISSING)&(u!=v)
    ii = (np.minimum(j,MISSING-1),np.arange(len(ids)))
    good,_ = valid_count(*(m[z][ii] for z in ("volume","amount","count")))
    good &= (m["count"][ii]>1)|(hi[ii]==lo[ii])
    width = hi[ii]-lo[ii]
    key = sel&good&(width>0)
    high,low = key&(u<v),key&(v<u)
    tally += [len(ids),b.sum(),same.sum(),left.sum(),right.sum(),(left&right&(u==v)).sum(),
              (sel&(u<v)).sum(),(sel&(v<u)).sum(),(sel&~good).sum(),(sel&good&(width==0)).sum(),
              high.sum(),low.sum(),(b&((mh!=h)|(ml!=l))).sum()]
    def seen(mk,price,level,tag):
        seen = (price>=level) if tag=="up" else (price<=level)
        out.add(tag,k,ids[mk],100.*seen[mk])
    for side,level,time,tag in ((left,up,u,"up"),(right,dn,v,"down")):
        seen(side,cl[np.minimum(time,240),ii[1]],level,tag)
    sign = np.where(u<v,1.,-1.)
    line = np.where(u<v,up,dn)
    extra = np.where(u<v,hi[ii]-up,dn-lo[ii])
    fraction = extra/np.maximum(1.,width)
    atOpen = sign*(o[ii]-line)>=0
    atEnd = sign*(cl[ii]-line)>=0
    amount = m["count"][ii]
    for tag,mk in (("firstU",sel&(u<v)),("firstL",sel&(v<u)),("useU",high),("useL",low)):
        out.add(tag,k,ids[mk],100.*atEnd[mk],100.*atOpen[mk])
    def logged(z):
        return np.log(np.where(key,z,1.))
    fields = [(logged(op),.40)]
    more = [(logged(width),.50),(fraction,.15),(logged(amount),1.10)]
    attrs = {"slot":j,"price":op/100,"ticks":width,"extra":extra,"frac":fraction*100,
             "open":atOpen*100.,"edge":100.*(extra==0),"n":amount,"hit":atEnd*100.,
             "any":100.*(atEnd|atOpen)}
    a,r = np.flatnonzero(high),np.flatnonzero(low)
    choose("base",k,ids,a,r,fields,[j],attrs,frames,filters[0])
    choose("close",k,ids,a,r,fields+more,[j,extra==0,atOpen],attrs,frames,filters[1])


def show(d,tag,g):
    if not len(g):
        return
    i,u,v = (g[a].to_numpy() for a in ("k","u","v"))
    assert (g.aslot==g.bslot).all()
    assert len(set(zip(np.r_[i,i],np.r_[u,v])))==2*len(i)
    if tag=="close":
        assert (g.aedge==g.bedge).all() and (g.aopen==g.bopen).all()
        print("max error",fmt(abs(g.afrac-g.bfrac).max(),abs(np.log(g.aprice/g.bprice)).max(),
                               abs(np.log(g.an/g.bn)).max(),abs(np.log(g.aticks/g.bticks)).max()))
    for name in ("price","ticks","extra","frac","open","edge","n","hit","any"):
        a,b = (g[j+name].to_numpy() for j in ("a","b"))
        report(d,i,u,v,a,b,tag+" "+name,annual=name in ("hit","any"),detail=name=="hit")
    x,y = g.ahit.to_numpy(),g.bhit.to_numpy()
    print("paired first and slots",tag,(g.aslot<=10).sum(),len(g.drop_duplicates(["k","aslot"])))
    for name,mask in (("early",g.aslot<=10),("later",g.aslot>10),("edge",g.aedge>0),
                      ("through",g.aedge==0),("inside",g.aopen==0),("outside",g.aopen>0)):
        z = mask.to_numpy()
        if z.any():
            report(d,i[z],u[z],v[z],x[z],y[z],tag+" "+name,annual=tag=="close",detail=False)


def run(d):
    panel(d)
    f = days(d)
    dates = range(2,len(d.eligible),3)
    out = Book(d)
    missing,frames = [],{"base":[],"close":[]}
    tally = np.zeros(13,np.int64)
    filters = np.zeros((2,3),np.int64)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        collect(k,ids,m,f,out,frames,tally,filters)
        if seq%100==0:
            print("read",seq,len(dates),tally[:3].tolist(),tally[10:12].tolist(),flush=True)
    print("days",len(dates),missing)
    print("base total,both,match,up,down,tie",tally[:6].tolist())
    print("first up,down,bad,flat,use up,down,badHL",tally[6:].tolist())
    print("options base/shape,pairs/upper/lower",filters.tolist())
    out.show(annual=tuple(out.records),detail=tuple(out.records))
    for tag,items in frames.items():
        if items:
            g = pd.concat(items,ignore_index=True)
            show(d,tag,g)


if __name__=="__main__":
    run(load(raw=True))
