"""E055。相邻合格日行业归属改变，新旧行业的日内联动在何时不同。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import logbp,report,delete,fmt


def locate(d):
    ind = d.daily["industry"].to_numpy()
    j,names = pd.factorize(ind.ravel())
    s = np.where(d.eligible.to_numpy(),j.reshape(ind.shape),-1)
    both = (s[:-1]>=0)&(s[1:]>=0)
    changed = np.zeros_like(s,bool)
    changed[1:] = both&(s[:-1]!=s[1:])
    i,j = np.where(changed)
    print("history",len(names),int((s>=0).sum()),int(both.sum()),len(i),len(np.unique(j)),len(np.unique(i)))
    until = np.zeros(s.shape[1],int)
    obs = []
    for t,u in zip(i,j):
        if t>=until[u]:
            obs.append((t,u,s[t-1,u],s[t,u]))
            until[u] = t+41
    return s,changed,np.array(obs,dtype=int).reshape(-1,4)


def series(d,s,changed,obs):
    raw = logbp(d.daily["close"],d.daily["open"]).to_numpy()
    assert not (np.isfinite(raw)&~d.eligible.to_numpy()).any()
    data = np.full((len(obs),41,5),np.nan)
    losses = np.zeros((3,6),int)
    for r,(i,u,o,n) in enumerate(obs):
        for h in range(-20,21):
            k = i+h
            cnt = losses[int(np.sign(h))+1]
            if k<0 or k>=len(raw):
                cnt[0] += 1
                continue
            a = raw[k]
            if not np.isfinite(a[u]):
                cnt[1] += 1
                continue
            valid = (s[k]>=0)&np.isfinite(a)&~changed[i]
            assert not valid[u]
            left,right = valid&(s[k]==o),valid&(s[k]==n)
            outer = valid&~left&~right
            missing = 2*(left.sum()<5)+1*(right.sum()<5)
            if missing or outer.sum()<150:
                cnt[2 if missing==2 else 3 if missing==1 else 4] += 1
                continue
            market = a[outer].mean()
            data[r,h+20] = a[u]-market,a[left].mean()-market,a[right].mean()-market,left.sum(),right.sum()
            cnt[5] += 1
    for k,c in enumerate(losses):
        print("follow",k,*map(int,c))
        assert c.sum()==len(obs)*(1 if k==1 else 20)
    return data


def measure(z,required):
    seen = np.isfinite(z[:,:,0])
    count = seen.sum(axis=1)
    ok = count>=required
    safe = np.maximum(count,1)
    def mean(x):
        return np.where(ok,np.where(seen,x,0).sum(axis=1)/safe,np.nan)
    def corr(x,y):
        u,v = x-mean(x)[:,None],y-mean(y)[:,None]
        norm = np.sqrt(mean(u*u)*mean(v*v))
        return np.divide(mean(u*v),norm,where=norm>0,out=np.full(len(z),np.nan))
    result = {}
    x = z[:,:,0]
    for k,idx in (("new",2),("old",1)):
        y = z[:,:,idx]
        result[k] = {"agree":mean(50*(1+np.sign(x)*np.sign(y))),"mae":mean(abs(x-y)),
                     "size":mean(z[:,:,idx+2]),"tie":mean(100.*((x==0)|(y==0)))}
        if required>1:
            result[k]["corr"] = corr(x,y)
    return result


def block(d,obs,data):
    i,u,o,n = obs.T
    common = np.ones(len(obs),bool)
    pre,now,post = slices = [measure(data[:,a],h) for a,h in
                     [(slice(None,20),10),(slice(20,21),1),(slice(21,None),10)]]
    for title,which in zip(("pre","now","post"),slices):
        mask = np.isfinite(which["new"]["agree"])
        print("visible",title,mask.sum(),len(np.unique(i[mask])),len(np.unique(u[mask])))
        if title!="now":
            common &= mask
        if mask.any():
            for key in which["new"]:
                report(d,i,u,u,which["new"][key],which["old"][key],title+key,detail=False,annual=False)
    print("common",common.sum(),len(np.unique(u[common])),len(np.unique(i[common])),
          len(np.unique(o[common])),len(np.unique(n[common])))
    if not common.any():
        return
    for key in pre["new"]:
        a,b,c,e = (v[arm][key] for v in (pre,post) for arm in ("new","old"))
        m = common&np.isfinite(a+b+c+e)
        if not m.any():
            continue
        r,s = i[m],u[m]
        for title,x,y in (("before",a,b),("after",c,e),("change",c-e,a-b)):
            report(d,r,s,s,x[m],y[m],title+key,detail=key in ("agree","corr","mae"))
        delta = (c-e-a+b)[m]
        for name,g in (("stock",s),("old",o[m]),("new",n[m])):
            print("drop",key,name,len(np.unique(g)),fmt(*delete(delta,g)))


def run(d):
    panel(d)
    s,changed,obs = locate(d)
    print("selected",len(obs))
    if not len(obs):
        return
    i,u,o,n = obs.T
    years = d.eligible.index[i].year
    for y in sorted(set(years)):
        m = years==y
        print("year",y,int(m.sum()),len(np.unique(u[m])),len(np.unique(i[m])))
    dates,num = np.unique(i,return_counts=True)
    for k in np.argsort(-num,kind="stable")[:10]:
        print("date",str(d.eligible.index[dates[k]].date()),int(num[k]))
    print("counts",len(np.unique(u)),len(np.unique(i)),len(np.unique(o)),len(np.unique(n)),
          len(np.unique(obs[:,2:],axis=0)))
    block(d,obs,series(d,s,changed,obs))


if __name__=="__main__":
    run(load(industry=True))
