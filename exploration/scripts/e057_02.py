"""E057 深入 1。冻结零分对一分，补入两分，检验极值一档相对相邻梯度的额外差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e057_01 import features
from .e036_05 import outside
from .daily_pairs import match
from .event_paths import segments,report,fmt


def extend(start,two,q,fs):
    i,u,v = start
    until = np.zeros(q.shape[1],int)
    rows = []
    eligible = possible = 0
    for day in np.unique(i):
        k = np.flatnonzero((i==day)&(until[u]<=day)&(until[v]<=day))
        eligible += len(k)
        w = np.flatnonzero(two[day]&(until<=day))
        if not len(w) or not len(k):
            continue
        cost = np.where(q[day,u[k,None]]==q[day,w],0.,np.inf)
        for x,d in fs:
            for ref in (u,v):
                a = abs(x[day,ref[k,None]]-x[day,w])/d
                cost += np.where(a<=1,a,np.inf)
        possible += np.isfinite(cost).any(axis=1).sum()
        h,l = np.where(np.isfinite(cost))
        for r in np.argsort(cost[h,l],kind="stable"):
            c = k[h[r]]
            ids = np.array([u[c],v[c],w[l[r]]])
            if (until[ids]<=day).all():
                rows.append((day,*ids))
                until[ids] = day+2
    print("extend",len(i),int(eligible),int(possible),len(rows))
    return np.array(rows,int).reshape(-1,4).T


def compare(d,i,ids,y,mask,tag,details=False):
    u,v,w = ids
    a,b,c = y
    t = mask&np.isfinite(a+b+c)
    for label,x,z,other in (("01",a,b,v),("12",b,c,w),("diff",a-b,b-c,w)):
        report(d,i[t],(v if label=="12" else u)[t],other[t],x[t],z[t],tag+label,
               annual=details or label=="diff",detail=details and label=="diff")


def run(d):
    panel(d)
    ready,q,fs,z = features(d)
    a,b,c = [ready&(z["ticks"]==j) for j in (0,1,2)]
    start = match(a,b,fs,1,equal=q)
    assert start.shape==(3,11570)
    i,u,v,w = extend(start,c,q,fs)
    ids = (u,v,w)
    sign = q[i,u]
    assert (sign==q[i,v]).all() and (sign==q[i,w]).all()
    print("members",len(i),len(set(i)),*[len(set(x)) for x in ids])
    def get(x):
        return np.stack([x[i,j] for j in ids])
    for name in ("body","gapT","net","amp","lprice","relative","size","hist","past","prior","step","other"):
        f = get(z[name])
        print("pre",name,fmt(*f.mean(axis=1),*np.abs(np.diff(f,axis=0)).mean(axis=1),
                                      (f[0]-2*f[1]+f[2]).mean()))
    gap,post = segments(d)
    sg,sp = sign*get(gap),sign*get(post)
    assert np.array_equal(np.isfinite(sg),np.isfinite(sp))
    live = np.isfinite(sp)
    full = live.all(axis=0)
    tail = i+1==len(gap)
    print("seen",*live.sum(axis=1),full.sum(),tail.sum(),len(set(i[full])),*[len(set(j[full])) for j in ids])
    for k in range(8):
        print("pattern",k,int((~tail&(live[0]*4+live[1]*2+live[2]==k)).sum()))
    for tag,f in (("gap",sg),("post",sp)):
        weight = np.array([1.,-2.,1.])[:,None]
        known = np.nansum(f*weight)
        lost = np.sum(abs(weight)*~live*~tail)
        print("own",tag,fmt(*np.nanmean(f,axis=1)),int(lost),fmt(known,-known/max(lost,1)))
    for tag,t in (("ok",full),("gone",~full&~tail)):
        if t.any():
            for name in ("price","amp","relative","body"):
                print("selection",tag,name,int(t.sum()),fmt(*get(z[name])[:,t].mean(axis=1)))
    keep = np.zeros(gap.shape,bool)
    for j in ids:
        keep[i,j] = True
    assert keep.sum()==3*len(i) and not (keep[1:]&keep[:-1]).any()
    sec = d.daily["industry"].to_numpy()
    g,p = [sign*get(outside(f,sec,keep)) for f in (gap,post)]
    sector = np.isfinite(g+p).all(axis=0)&full
    print("sector",sector.sum(),len(set(i[sector])),*[len(set(j[sector])) for j in ids])
    low = z["price"][i,u]<10
    groups = (("up",sign>0),("down",sign<0),("low",low),("high",~low))
    for tag,x in (("gap",sg),("step",get(z["step"])),("edge",sg-get(z["step"])),("post",sp)):
        compare(d,i,ids,x,full,tag,True)
        for name,m in groups:
            compare(d,i,ids,x,m&full,tag+name)
    for tag,x,y in (("gap",sg,g),("post",sp,p)):
        for name,z0 in (("raw",x),("peer",x-y),("net",y)):
            compare(d,i,ids,z0,sector,name+tag,True)
        for name,m in groups:
            compare(d,i,ids,y,sector&m,"net"+tag+name)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
