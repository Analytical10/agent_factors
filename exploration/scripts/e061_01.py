"""E061。波动偏在午后还是早段，与次日早盘波动的关系。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,valid_count
from .e045_01 import active
from .e046_01 import count
from .event_paths import report,logbp,fmt,segments,delete
from .daily_pairs import match


def measure(m):
    _,ok,o,c,h,l = active(m)
    v,a,n = (m[k] for k in ("volume","amount","count"))
    live,zero = valid_count(v,a,n)
    good = (live&ok)|zero
    def sq(a,b):
        return (10000*np.log(np.where(ok,a,1)/np.where(ok,b,1)))**2
    return good,ok,h,l,sq(h,l),sq(c,o),n


def setup(d,dates):
    h = d.daily
    cl,op,raw,amt = (h[k].astype(float) for k in ("close","open","raw_close","amount"))
    amp = logbp(h["high"],h["low"])
    def log(x):
        return np.log(x.where(x>0))
    hist = amt.shift().rolling(20).median()
    f = {"amp":amp,"net":logbp(cl,cl.shift()),"body":logbp(cl,op),"Tgap":logbp(op,cl.shift()),
         "price":log(raw),"history":log(amp.shift().rolling(20).mean()),"volume":log(hist),
         "size":log(h["float_mv"].astype(float).shift()),"relative":log(amt/hist),
         "prior":amp.shift(),"past":amp.shift().rolling(5).mean()}
    f = {k:z.to_numpy() for k,z in f.items()}
    for key in ("R","lnR","B","pm","share","first","last","early","aft","active"):
        f[key] = np.full(cl.shape,np.nan)
    missing = []
    counts = np.zeros(3,np.int64)
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        good,ok,_,_,r,b,n = measure(m)
        s = r[1:].sum(axis=0)
        valid = good[1:].all(axis=0)&(s>0)
        counts += [len(ids),good[1:].all(axis=0).sum(),valid.sum()]
        j = ids[valid]
        total = s[valid]
        f["R"][k,j],f["lnR"][k,j] = np.sqrt(total),.5*np.log(total)
        f["B"][k,j] = np.sqrt(b[1:,valid].sum(axis=0))
        f["pm"][k,j] = 100*r[121:,valid].sum(axis=0)/total
        f["share"][k,j] = 100*n[121:,valid].sum(axis=0)/n[1:,valid].sum(axis=0)
        f["first"][k,j] = np.sqrt(r[1:31,valid].sum(axis=0))
        f["last"][k,j] = np.sqrt(r[211:,valid].sum(axis=0))
        f["early"][k,j] = np.sqrt(r[1:121,valid].sum(axis=0))
        f["aft"][k,j] = np.sqrt(r[121:,valid].sum(axis=0))
        f["active"][k,j] = 100.*ok[1:238,valid].all(axis=0)
        if seq%50==0:
            print("read T",seq,len(dates),counts.tolist(),flush=True)
    print("sample",len(dates),missing,counts.tolist())
    return f


def pair(d,f,extra=(),sector=False):
    a = f["pm"]>=50
    b = f["pm"]<=100/3
    limits = [("lnR",.15),("amp",85),("net",80),("history",.30),("price",.5)]+list(extra)
    feats = [(f[k],w) for k,w in limits]
    valid = np.isfinite(sum(x for x,w in feats))
    sec = d.daily["industry"].to_numpy()
    sign = np.sign(f["net"])
    block = sign
    if sector:
        codes = pd.factorize(sec.ravel())[0].reshape(sec.shape)
        valid &= codes>=0
        block = 3*codes+sign
    print("before",count(a),count(b))
    print("ready",count(a&valid),count(b&valid))
    i,u,v = match(a&valid,b&valid,feats,1,equal=block)
    assert (sign[i,u]==sign[i,v]).all()
    assert (np.diff(np.unique(i))>=3).all()
    for key,w in limits:
        dif = abs(f[key][i,u]-f[key][i,v])
        assert (dif<=w+1e-8).all()
        print("mad",key,fmt(dif.mean()))
    print("matched",len(i),len(np.unique(u)),len(np.unique(v)),len(np.unique(i)),(sec[i,u]==sec[i,v]).sum())
    return i,u,v


def morning(d,idx):
    i,u,v = idx
    target = {}
    missing = []
    days = np.unique(np.r_[i-1,i+1])
    days = days[(days>=0)&(days<len(d.eligible))]
    anchors = np.unique(i)
    assert not np.intersect1d(days,anchors).size
    where = np.full(len(d.eligible.columns),-1,int)
    tally = np.zeros(3,np.int64)
    for s in ("pre","next"):
        for name in ("range","body","width","trades"):
            target[s+name] = np.full((len(i),2),np.nan)
    for seq,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        grade,ok,h,l,r,b,n = measure({key:z[1:31] for key,z in m.items()})
        valid = grade.all(axis=0)&ok.any(axis=0)
        tally += [len(ids),grade.all(axis=0).sum(),valid.sum()]
        high = np.where(ok,h,-np.inf).max(axis=0)
        low = np.where(ok,l,np.inf).min(axis=0)
        half = 10000*np.log(np.where(valid,high,1)/np.where(valid,low,1))
        where.fill(-1)
        where[ids[valid]] = np.flatnonzero(valid)
        for label,delta in (("pre",-1),("next",1)):
            at = np.flatnonzero(i+delta==k)
            if not len(at):
                continue
            xx = where[np.stack([u[at],v[at]],axis=1)]
            for name,t in (("range",np.sqrt(r.sum(axis=0))),("body",np.sqrt(b.sum(axis=0))),
                           ("width",half),("trades",n.sum(axis=0))):
                target[label+name][at] = np.where(xx>=0,t[xx],np.nan)
        if seq%100==0:
            print("read adjacent",seq,len(days),tally.tolist(),flush=True)
    print("adjacent",len(days),missing,tally.tolist())
    return target


def inspect(d,f,idx,r):
    i,u,v = idx
    def take(mat):
        return np.stack([mat[i,j] for j in (u,v)],axis=1)
    def line(name,mat,mask=None,detail=True):
        sel = np.ones(len(i),bool) if mask is None else mask
        if sel.any():
            x,y = mat[sel].T
            report(d,i[sel],u[sel],v[sel],x,y,name,detail=detail,annual=detail)
    for key in f:
        line("T"+key,take(f[key]),detail=key in ("pm","R","history","share","prior","relative"))
    g,_ = segments(d)
    r["nextgap"] = abs(take(g))
    r["pregap"] = abs(np.stack([f["Tgap"][i-1,j] for j in (u,v)],axis=1))
    tail = i+1>=len(d.eligible)
    for name in ("gap","range","body","width","trades"):
        pre,nxt = r["pre"+name],r["next"+name]
        line("pre"+name,pre)
        line("next"+name,nxt)
        before = np.isfinite(pre).all(axis=1)
        after = np.isfinite(nxt).all(axis=1)
        joint = before&after
        assert not np.isfinite(nxt[tail]).any()
        a,b = np.isfinite(nxt).T
        miss = ~after&~tail
        print("missing",name,tail.sum(),(~a&b).sum(),(a&~b).sum(),(~a&~b&~tail).sum(),joint.sum())
        line("p0"+name,pre,joint,False)
        line("p1"+name,nxt,joint,False)
        line("diff"+name,nxt-pre,joint)
        if name in ("range","gap","width"):
            for label,sel in (("up",f["net"][i,u]>0),("down",f["net"][i,u]<0),("level",f["net"][i,u]==0)):
                line(label+name,nxt,after&sel)
                line(label+"diff"+name,nxt-pre,joint&sel)
            for fld in ("amp","R","pm","relative","prior"):
                line(name+"seen"+fld,take(f[fld]),after,False)
                line(name+"miss"+fld,take(f[fld]),miss,False)
            if miss.any():
                delta = (nxt[:,0]-nxt[:,1])[after]
                print("offset",name,miss.sum(),fmt(-delta.sum()/miss.sum()))
    s = r["nextrange"]
    finite = np.isfinite(s).all(axis=1)
    line("dailyNet",take(f["net"]),finite,False)
    line("lateMinusEarly",take(f["last"]-f["first"]),finite,False)


def run(d):
    panel(d)
    dates = list(range(1,len(d.eligible),6))
    f = setup(d,dates)
    idx = pair(d,f)
    if len(idx[0]):
        r = morning(d,idx)
        inspect(d,f,idx,r)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
