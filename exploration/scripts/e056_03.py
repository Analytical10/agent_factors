"""E056 深入 2。两个日期使用相同交易日间隔，另固定相对成交的分母。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .event_paths import segments,report,fmt,delete
from .e050_01 import losses
from .e056_01 import calendar,setup,compare


def lock(idx,origin,target):
    j,u,v = idx[:,np.isin(idx[0],origin)]
    lines = dict(zip(origin,target))
    assert len(lines)==len(origin)
    i = np.array([lines[t] for t in j])
    return i,j,u,v


def collect(d,role,info,z,g,p,detail=True):
    i,j,u,v = info
    ready = np.isfinite(z["net"])
    ok = ready[i,u]&ready[i,v]
    a,b = ready[i,u],ready[i,v]
    common = ok&np.isfinite(g[i,u]+g[i,v]+p[i,u]+p[i,v])
    amount = ok&np.isfinite(z["amount"][i,u]+z["amount"][i,v])
    print("stage",role,len(i),len(set(u)),len(set(v)),len(set(i)),int((~a&b).sum()),int((a&~b).sum()),
          int((~a&~b).sum()),int(ok.sum()),int(amount.sum()),int(common.sum()))
    r = {}
    def field(k,mask,x,y):
        use = mask&np.isfinite(x+y)
        n = np.bincount(i[use],minlength=len(g))
        total = np.bincount(i[use],weights=(x-y)[use],minlength=len(g))
        r[k] = n,np.where(n>0,total/np.maximum(n,1),np.nan)
        if detail:
            report(d,i[mask],u[mask],v[mask],x[mask],y[mask],role+k,
                   annual=k in ("net","gap","post","amount","frozen","base"),
                   detail=k in ("amount","post","gap","net"))
    for k in ("past","prior","last5","gapT","dayT","net","amount"):
        f = z[k]
        field(k,ok,f[i,u],f[i,v])
    for k,f in (("gap",g),("post",p)):
        field(k,ok,f[i,u],f[i,v])
        if detail:
            losses(i,u,v,ok,f,role+k)
    field("seen",common,z["net"][i,u],z["net"][i,v])
    x,y = [z["cash"][i,c]-z["cash"][j,c] for c in (u,v)]
    assert np.isfinite((x+y)[amount]).all()
    field("base",amount,x,y)
    field("frozen",amount,z["amount"][i,u]+x,z["amount"][i,v]+y)
    assert np.allclose(r["amount"][1]+r["base"][1],r["frozen"][1],equal_nan=True)
    if detail:
        for title,take in (("yes",common),("no",ok&~common&(i+1<len(g)))):
            for k in ("net","ampT","amount"):
                f = z[k]
                if take.any():
                    report(d,i[take],u[take],v[take],f[i[take],u[take]],f[i[take],v[take]],
                           role+title+k,detail=False,annual=False)
    return r


def same_months(d,day,fresh,aged):
    dates = d.eligible.index[day[:,0]]
    for name in ("amount","net","gap","post"):
        col = []
        for path in (fresh,aged):
            for data,t in zip(path,day.T):
                col.append(data[name][1][t])
        if name=="amount":
            for data,t in zip(aged,day.T):
                col.append(data["frozen"][1][t])
        z = np.stack(col)
        seen = np.isfinite(z).all(axis=0)
        a,b,c,e = z[:4]
        target = np.vstack([a-b,c-e,c-a,e-b,(c-a)-(e-b)])
        if name=="amount":
            x,y = z[-2:]
            target = np.vstack([target,x-y,x-a,y-b])
        for tag,m in [("all",seen)]+[(yr,seen&(dates.year==yr)) for yr in np.unique(dates.year)]:
            if m.any():
                print("levels",name,tag,int(m.sum()),fmt(*z[:,m].mean(axis=1)))
                print("contrast",name,tag,int(m.sum()),fmt(*target[:,m].mean(axis=1)))
        for k,x in enumerate(target):
            print("leave",name,k,fmt(*delete(x[seen],dates[seen].values)))


def run(d):
    panel(d)
    day = calendar(d)
    day = day[(2*day[:,1]-day[:,0])>=0]
    e,c = day.T
    prior = c-(e-c)
    assert len(np.unique(prior))==len(day)
    a,b,fs,sector,z = setup(d,day)
    first = match(a,b,fs,1,equal=sector)
    m,n,earlier,_,_ = setup(d,np.column_stack((c,prior)))
    old = match(m&np.isin(np.arange(len(a)),prior)[:,None],n&np.isin(np.arange(len(a)),prior)[:,None],
                earlier,1,equal=sector)
    g,p = segments(d)
    fresh = [collect(d,name,lock(first,ix,ix),z,g,p,False)
             for name,ix in (("m0",e),("c0",c))]
    aged = [collect(d,"end",lock(first,c,e),z,g,p),collect(d,"prev",lock(old,prior,c),z,g,p)]
    compare(d,day,*aged)
    same_months(d,day,fresh,aged)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
