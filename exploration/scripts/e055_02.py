"""E055 深入 1。固定一只旧行业和一只新行业未换标股，使用同日同组参照。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import logbp,report,delete,fmt
from .e055_01 import locate,measure


def pick(d,s,changes,obs):
    size = d.daily["float_mv"].shift().to_numpy(float)
    rows,errors = [],[]
    for t,u,o,n in obs:
        z = size[t]
        ready = np.isfinite(z)&(z>0)&(s[t]==s[t-1])&~changes[t]
        l,r = (np.flatnonzero(ready&(s[t]==h)) for h in (o,n))
        if not len(l) or not len(r) or not np.isfinite(z[u]) or z[u]<=0:
            continue
        v,w = [a[np.argmin(abs(np.log(z[a]/z[u])))] for a in (l,r)]
        rows.append((t,u,o,n,v,w))
        errors.append(abs(np.log(z[[v,w]]/z[u])))
    if rows:
        print("distance",*np.round(np.mean(errors,axis=0),4),*np.round(np.max(errors,axis=0),4))
    return np.array(rows,int).reshape(-1,6)


def sample(d,s,changes,rows):
    a = logbp(d.daily["close"],d.daily["open"]).to_numpy()
    data = np.full((3,len(rows),40,5),np.nan)
    loss = np.zeros((2,5),int)
    for z,(t,u,o,n,v,w) in enumerate(rows):
        triple = np.array([u,v,w])
        assert len(set(triple))==3
        for h,j in enumerate(np.r_[-20:0,1:21]):
            i = t+j
            cnt = loss[int(j>0)]
            if i<0 or i>=len(a):
                cnt[0] += 1
                continue
            if not np.isfinite(a[i,u]):
                cnt[1] += 1
                continue
            if not np.isfinite(a[i,v]+a[i,w]):
                cnt[2] += 1
                continue
            usable = (s[i]>=0)&np.isfinite(a[i])&~changes[t]
            usable[triple] = False
            old,new = usable&(s[i]==o),usable&(s[i]==n)
            rest = usable&~old&~new
            if min(old.sum(),new.sum())<5 or rest.sum()<150:
                cnt[3] += 1
                continue
            mk = a[i,rest].mean()
            data[:,z,h,0] = a[i,triple]-mk
            data[:,z,h,1:] = [a[i,old].mean()-mk,a[i,new].mean()-mk,old.sum(),new.sum()]
            cnt[4] += 1
    for k,y in enumerate(loss):
        print("follow",k,*map(int,y))
        assert y.sum()==len(rows)*20
    return data


def run(d):
    panel(d)
    s,changes,obs = locate(d)
    rows = pick(d,s,changes,obs)
    i,u,o,n,v,w = rows.T
    print("selected",len(rows),len(set(i)),len(set(u)),len(set(v)),len(set(w)))
    if not len(i):
        return
    data = sample(d,s,changes,rows)
    before,after = ([measure(a[:,p],10) for a in data] for p in (slice(0,20),slice(20,None)))
    seen = []
    for m in (before,after):
        a = np.isfinite(m[0]["old"]["agree"])
        print("visible",a.sum(),len(set(u[a])),len(set(i[a])))
        seen.append(a)
    keep = seen[0]&seen[1]
    print("common",keep.sum(),len(set(u[keep])),len(set(i[keep])),len(set(v[keep])),len(set(w[keep])),
          len(set(zip(i[keep],v[keep]))),len(set(zip(i[keep],w[keep]))))
    for key in ("agree","mae","corr"):
        def gap(z):
            return z["new"][key]-z["old"][key]
        a,b = (np.stack([gap(arm) for arm in m]) for m in (before,after))
        ok = keep&np.isfinite(a+b).all(axis=0)
        if not ok.any():
            continue
        t,x = i[ok],u[ok]
        a,b = a[:,ok],b[:,ok]
        for k,tag in enumerate(("event","old","new")):
            report(d,t,x,x,b[k],a[k],key+tag,detail=False)
        change = b-a
        y = .5*(change[1]+change[2])
        report(d,t,x,x,change[0],y,key+"net")
        delta = change[0]-y
        for k,g in (("stock",x),("old",v[ok]),("new",w[ok]),("left",o[ok]),("right",n[ok])):
            print("drop",key,k,len(set(g)),fmt(*delete(delta,g)))
        for day in np.unique(t):
            z = t==day
            print("batch",key,str(d.eligible.index[day].date()),int(z.sum()),
                  fmt(*change[:,z].mean(axis=1),delta[z].mean()))


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
