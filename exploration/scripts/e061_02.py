"""E061 深入 1。另一批事件日，先配入前一日风险和活动，再看次日同段。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import report
from .minute_compare import grid
from .e061_01 import measure,setup,pair,inspect
from .e043_01 import peer_mean


def halfhour(d,days):
    mats = {w:np.full(d.eligible.shape,np.nan) for w in ("range","body","width","trades")}
    missing = []
    stats = np.zeros(3,np.int64)
    for seq,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        grade,ok,h,l,r,b,n = measure({key:z[1:31] for key,z in m.items()})
        valid = grade.all(axis=0)&ok.any(axis=0)
        stats += [len(ids),grade.all(axis=0).sum(),valid.sum()]
        high = np.where(ok,h,-np.inf).max(axis=0)
        low = np.where(ok,l,np.inf).min(axis=0)
        half = 10000*np.log(np.where(valid,high,1)/np.where(valid,low,1))
        for key,t in (("range",np.sqrt(r.sum(axis=0))),("body",np.sqrt(b.sum(axis=0))),
                      ("width",half),("trades",n.sum(axis=0))):
            mats[key][k,ids[valid]] = t[valid]
        if seq%100==0:
            print("read half",seq,len(days),stats.tolist(),flush=True)
    print("half",len(days),stats.tolist(),missing)
    return mats


def subset(idx,pre,nxt):
    i,u,v = idx
    return {tag+k:np.stack([x[i+offset,j] for j in (u,v)],axis=1)
            for tag,mats,offset in (("pre",pre,-1),("next",nxt,1)) for k,x in mats.items()}


def peer_test(d,idx,pre,nxt,used,prefix):
    i,u,v = idx
    sec = d.daily["industry"].to_numpy()
    others = d.eligible.to_numpy()&~used
    for key in ("range","width"):
        raw = subset(idx,{key:pre[key]},{key:nxt[key]})
        actual,peer = [],[]
        for label,offset,mat in (("pre",-1,pre[key]),("next",1,nxt[key])):
            y = np.full_like(mat,np.nan)
            t = np.unique(i)
            y[t] = mat[t+offset]
            f = peer_mean(y,others,sec)[0]
            actual.append(raw[label+key])
            peer.append(np.stack([f[i,j] for j in (u,v)],axis=1))
        def show(label,mat,mask,detail=True):
            if mask.any():
                x,y = mat[mask].T
                report(d,i[mask],u[mask],v[mask],x,y,prefix+key+label,annual=detail,detail=detail)
        ok = np.isfinite(actual[0]+actual[1]).all(axis=1)
        fit = ok&np.isfinite(peer[0]+peer[1]).all(axis=1)
        print("peers",prefix,key,len(i),int(ok.sum()),int(fit.sum()))
        for tag,x,m in (("Before",actual[0],peer[0]),("After",actual[1],peer[1]),
                        ("Change",actual[1]-actual[0],peer[1]-peer[0])):
            show(tag+"Full",x,ok)
            show(tag+"Both",x,fit,False)
            show(tag+"Peer",m,fit,False)
            show(tag+"Net",x-m,fit)


def run(d):
    panel(d)
    dates = list(range(4,len(d.eligible)-1,6))
    f = setup(d,dates)
    pre = halfhour(d,[k-1 for k in dates])
    f["baseR"] = np.full(d.eligible.shape,np.nan)
    f["baseN"] = np.full(d.eligible.shape,np.nan)
    f["baseR"][1:] = pre["range"][:-1]
    z = pre["trades"][:-1]
    f["baseN"][1:] = np.log(np.where(z>0,z,np.nan))
    orig = pair(d,f)
    idx = pair(d,f,extra=(("prior",100),("baseR",50),("baseN",.70)))
    used = np.zeros(d.eligible.shape,bool)
    for i,u,v in (orig,idx):
        used[i,u] = used[i,v] = True
    print("overlap",len(set(zip(*orig))&set(zip(*idx))),
          len(set(zip(*orig[:2]))&set(zip(*idx[:2]))))
    nxt = halfhour(d,[k+1 for k in dates])
    i,u,v = orig
    for name in ("prior","baseR","baseN","relative","R","history","pm"):
        a = f[name]
        report(d,i,u,v,a[i,u],a[i,v],"loose"+name,annual=False,detail=False)
    r0 = subset(orig,pre,nxt)
    for key in ("range","body","width","trades"):
        a,b = r0["pre"+key],r0["next"+key]
        for label,m in (("Pre",a),("Next",b),("Diff",b-a)):
            report(d,i,u,v,m[:,0],m[:,1],"loose"+label+key)
    inspect(d,f,idx,subset(idx,pre,nxt))
    peer_test(d,orig,pre,nxt,used,"orig")
    peer_test(d,idx,pre,nxt,used,"tight")


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
