"""E059。固定同一同行及同日落差，比较历史联动不同的两股次日收敛程度。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import logbp,segments,report,paths,delete,fmt
from .missing_legs import loss
from .e046_01 import count


def data(d):
    h = d.daily
    cl = h["close"].astype(float)
    ret = logbp(cl,cl.shift())
    gap = logbp(h["open"],cl.shift())
    vol = ret.shift().rolling(60).std()
    cash = h["amount"].astype(float)
    ref = cash.shift().rolling(20).median()
    def log(x):
        return np.log(x.astype(float).where(x>0))
    features = {"net":ret,"Tgap":gap,"Tday":ret-gap,"amp":logbp(h["high"],h["low"]),
                "hist":vol,"lvol":log(vol),"cash":log(ref),"relative":log(cash/ref),
                "price":log(h["raw_close"]),"size":log(h["float_mv"].shift()),
                "past":logbp(cl.shift(),cl.shift(6)),"old":ret.shift()}
    return {k:x.to_numpy() for k,x in features.items()}


def standard(z):
    z = z-z.mean(axis=0)
    w = np.sqrt((z*z).sum(axis=0))
    return np.divide(z,w,out=np.full_like(z,np.nan),where=w>0)


def peers(k,ids,f):
    h = standard(f["net"][k-60:k,ids])
    return h.T@h


def triads(d,f,similar=peers,extra=(),required=None):
    sec = d.daily["industry"].to_numpy()
    constraints = [("net",40),("Tgap",60),("lvol",.35),("cash",1.)]+list(extra)
    base = pd.notna(sec)&np.isfinite(f["net"])
    ok = base&np.isfinite(sum(f[a] for a,w in constraints))
    if required is not None:
        ok &= required
    print("base,ready",count(base),count(ok))
    hold = np.zeros(ok.shape[1],int)
    n = np.zeros(9,np.int64)
    rows = []
    for k in np.flatnonzero(ok.any(axis=1)):
        pool = np.flatnonzero(ok[k])
        groups = pd.factorize(sec[k,pool])[0]
        for g in np.unique(groups):
            ids = pool[groups==g]
            if len(ids)<3:
                continue
            rho = similar(k,ids,f)
            drift = f["net"][k,ids]
            diff = drift[:,None]-drift
            side = (abs(diff)>=100)&(abs(diff)<=400)
            high,low = side&(rho>=.55),side&(rho<=.25)
            n[:4] += [len(ids),side.sum(),high.sum(),low.sum()]
            if not high.any() or not low.any():
                continue
            x,u = np.where(high)
            # 两只参照须在中心股的同一侧。
            r,v = np.where(low[x]&(np.sign(diff[x,u,None])==np.sign(diff[x])))
            x,u = x[r],u[r]
            n[4] += len(x)
            if not len(x):
                continue
            cost = np.zeros(len(x))
            for field,w in constraints:
                z = f[field][k,ids]
                step = abs(z[u]-z[v])/w
                cost += np.where(step<=1,step,np.inf)
            valid = np.isfinite(cost)
            n[5] += valid.sum()
            if not valid.any():
                continue
            n[6] += len(np.unique(x[valid]))
            a,b,c = ids[x],ids[u],ids[v]
            valid &= (hold[a]<=k)&(hold[b]<=k)&(hold[c]<=k)
            n[7] += valid.sum()
            ix = np.flatnonzero(valid)
            for t in ix[np.argsort(cost[ix],kind="stable")]:
                if hold[a[t]]<=k and hold[b[t]]<=k and hold[c[t]]<=k:
                    rows.append((k,a[t],b[t],c[t],rho[x[t],u[t]],rho[x[t],v[t]]))
                    hold[a[t]]=hold[b[t]]=hold[c[t]]=k+2
                    n[8] += 1
    print("stage",n.tolist())
    z = np.asarray(rows,dtype=float).reshape(-1,6)
    i,a,u,v = z[:,:4].astype(int).T
    print("counts",len(i),*[len(np.unique(x)) for x in (a,u,v,i,sec[i,a])])
    assert (sec[i,a]==sec[i,u]).all() and (sec[i,a]==sec[i,v]).all()
    for key,w in constraints:
        assert (abs(f[key][i,u]-f[key][i,v])<=w+1e-7).all()
    used = np.zeros_like(ok)
    used[i,a] = used[i,u] = used[i,v] = True
    assert used.sum()==3*len(i) and not (used[1:]&used[:-1]).any()
    return (i,a,u,v),z[:,4],z[:,5]


def analyze(d,f,idx,h,l):
    i,a,u,v = idx
    t = f["net"]
    q = np.sign(t[i,a]-t[i,u])
    assert (q==np.sign(t[i,a]-t[i,v])).all()
    print("anchor directions",(q==1).sum(),(q==-1).sum())
    assert (h>=.55).all() and (l<=.25).all()
    g,p = segments(d)
    seen = np.isfinite(g[i,u]+g[i,v]+p[i,u]+p[i,v])
    all3 = seen&np.isfinite(g[i,a]+p[i,a])
    miss = ~seen&(i+1<len(t))
    def row(label,x,y,mask=None,annual=False,detail=False):
        m = np.ones(len(i),bool) if mask is None else mask
        if m.any():
            report(d,i[m],u[m],v[m],x[m],y[m],label,annual=annual,detail=detail)
    row("rho",h,l,annual=True)
    for field in ("net","Tgap","Tday","amp","hist","lvol","cash","relative","price","size","past","old"):
        z = f[field]
        mult = q if field in ("net","Tgap","Tday","past","old") else 1
        x,y = mult*z[i,u],mult*z[i,v]
        row(field,x,y,annual=field in ("net","past","old"))
        if field in ("net","Tgap","lvol","cash"):
            print("mad",field,fmt(np.mean(abs(x-y))))
        if field in ("net","amp","hist","relative","past"):
            row("ok "+field,x,y,seen)
            row("miss "+field,x,y,miss)
    row("spread",q*(t[i,a]-t[i,u]),q*(t[i,a]-t[i,v]),annual=True)
    both = paths(d,i,u,v,q,parts=(g,p),groups=(("up",q>0),("down",q<0)))
    assert np.array_equal(both,seen)
    print("anchor visible",np.isfinite(p[i,a]+g[i,a]).sum(),all3.sum(),len(np.unique(a[all3])))
    sec = d.daily["industry"].to_numpy()
    for name,z in (("gap",g),("post",p)):
        loss(d,i,u,v,q,z,name)
        x,y = q*(z[i,u]-z[i,a]),q*(z[i,v]-z[i,a])
        row("rel "+name,x,y,all3,True,True)
        row("toward "+name,100.*(x>0),100.*(y>0),all3,True,True)
        delta = (q*(z[i,u]-z[i,v]))[seen]
        labels = pd.factorize(sec[i[seen],a[seen]])[0]
        print("omit",name,"anchor",fmt(*delete(delta,a[seen])),"sector",fmt(*delete(delta,labels)))
        assert np.allclose((x-y)[all3],(q*(z[i,u]-z[i,v]))[all3])


def run(d):
    panel(d)
    f = data(d)
    idx,h,l = triads(d,f)
    if len(h):
        analyze(d,f,idx,h,l)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
