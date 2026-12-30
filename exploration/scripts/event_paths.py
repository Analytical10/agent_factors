"""已登记同日事件配对的价格路径描述。以 T+1 开盘严格切分，单位对数基点。"""
import numpy as np
import pandas as pd


def logbp(x,y):
    x,y = x.astype(float),y.astype(float)
    return 10000*np.log((x/y).where((x>0)&(y>0)))


def segments(d):
    close = d.daily["close"]
    op = d.after("open",1)
    nx = d.after("close",1)
    return logbp(op,close).to_numpy(),logbp(nx,op).to_numpy()


def grouped(x,g):
    _,ix = np.unique(g,return_inverse=True)
    n = np.bincount(ix)
    sums = np.bincount(ix,weights=x)
    return sums,n


def delete(x,g):
    sums,n = grouped(x,g)
    if len(n)<2:
        return (np.nan,)*3
    m = (x.sum()-sums)/(len(x)-n)
    return m.min(),m.max(),np.sqrt((len(m)-1)*np.mean((m-m.mean())**2))


def fmt(*m):
    return " ".join(f"{v:.3f}" for v in m)


def report(d,i,u,v,x,y,label,*,detail=True,annual=True,own=True):
    """x、y 一一对应，可带缺失。事件日和事件股等权仅为集中性检查。"""
    t,s = d.eligible.axes
    ok = np.isfinite(x)&np.isfinite(y)
    if own:
        def single(a):
            mask = np.isfinite(a)
            return (mask.sum(),round(float(a[mask].mean()),3) if mask.any() else None)
        print(label,"input n/e/c/d",len(i),s[u].nunique(),s[v].nunique(),t[i].nunique(),
              "own",single(x),single(y),"pair loss",len(i)-ok.sum())
    if not ok.any():
        print(label,"empty")
        return ok
    a,b,t0,e,c = x[ok],y[ok],t[i[ok]],u[ok],v[ok]
    z = a-b
    def line(name,m):
        print(name,m.sum(),len(np.unique(e[m])),len(np.unique(c[m])),t0[m].nunique(),
              fmt(a[m].mean(),b[m].mean(),z[m].mean(),np.median(z[m]),100*np.mean(z[m]>0)))
    line(label+" all",np.ones(len(z),bool))
    if annual:
        for yr in np.unique(t0.year):
            line(str(yr),t0.year==yr)
    if detail:
        es,en = grouped(z,e)
        ds,dn = grouped(z,t0.values)
        ge = en>=10
        print("eq stock+/n,mean,10+ pos/n,day+/n,mean,ties",
              (es>0).sum(),len(en),fmt((es/en).mean()),(es[ge]>0).sum(),ge.sum(),
              (ds>0).sum(),len(dn),fmt((ds/dn).mean()),(z==0).sum())
        print("delete day min max se; month min max se",
              fmt(*delete(z,t0.values),*delete(z,t0.to_period('M').asi8)))
    return ok


def paths(d,i,u,v,sign,*,parts=None,groups=(),info=()):
    g,p = segments(d) if parts is None else parts
    t,s = d.eligible.axes
    sign = np.broadcast_to(np.asarray(sign,dtype=float),i.shape)
    assert np.all(np.isin(sign,[-1,1])) and (u!=v).all()
    assert d.eligible.to_numpy()[i,u].all() and d.eligible.to_numpy()[i,v].all()
    assert i.min()>=0 and i.max()<len(t)
    tail = i+1>=len(t)
    print("n/tail",len(i),tail.sum(),"n/e/c/d,x,y,delta,median,%positive")
    for name,f in info:
        report(d,i,u,v,f[i,u],f[i,v],name,detail=False,annual=False)
    masks = []
    for nm,z in (("gap",g),("post",p)):
        x,y = sign*z[i,u],sign*z[i,v]
        ok = report(d,i,u,v,x,y,nm)
        masks.append(ok)
        lost = ~ok&~tail
        if lost.any():
            print("nonterminal missing n, mean needed to offset (diagnosis only)",
                  lost.sum(),fmt(-(x-y)[ok].sum()/lost.sum()))
        for title,mask in groups:
            report(d,i[mask],u[mask],v[mask],x[mask],y[mask],nm+" "+title,
                   detail=(nm=="post"),annual=(nm=="post"))
    both = masks[0]&masks[1]
    print("both",both.sum(),s[u[both]].nunique(),s[v[both]].nunique(),t[i[both]].nunique())
    if both.any() and not np.array_equal(*masks):
        for nm,z in (("gap",g),("post",p)):
            x,y = (sign[both]*z[i[both],a[both]] for a in (u,v))
            print(nm,"common",fmt(x.mean(),y.mean(),(x-y).mean()))
    return both
