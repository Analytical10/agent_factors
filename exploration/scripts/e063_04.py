"""E063 深入 3。同日对齐相反的先前日内差，后段不预扣前差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .e036_05 import outside
from .e063_03 import recover
from .event_paths import logbp,report,segments,fmt


def mirrors(i,q,pre):
    pairs = []
    used = np.zeros(len(i),bool)
    for day in np.unique(i):
        for side in (1,-1):
            keep = (i==day)&(q==side)
            a,b = np.flatnonzero(keep&(pre>0)),np.flatnonzero(keep&(pre<0))
            cost = abs(pre[a,None]+pre[b])
            x,y = np.where(cost<=20)
            for j in np.argsort(cost[x,y],kind="stable"):
                c,e = a[x[j]],b[y[j]]
                if used[c] or used[e]:
                    continue
                pairs.append((c,e))
                used[c] = used[e] = True
    return np.array(pairs,dtype=int).reshape(-1,2)


def run(d):
    panel(d)
    (i,u,v),q = recover(d)
    h = d.daily
    sec = h["industry"].to_numpy()
    day = logbp(h["close"],h["open"]).to_numpy()
    op = logbp(h["open"],h["close"].shift()).to_numpy()
    def records(x,k):
        ix = i+k
        active = np.zeros(sec.shape,bool)
        active[ix,u] = active[ix,v] = True
        def pair(z):
            return q[:,None]*np.stack((z[ix,u],z[ix,v]),axis=1)
        return pair(x),pair(outside(x,sec,active))
    prev = np.stack([records(day,-j) for j in range(1,6)]).mean(axis=0)
    pre = prev[1,:,0]-prev[1,:,1]
    pairs = mirrors(i,q,pre)
    jj = pairs.ravel()
    def counts(s,m):
        print("count",s,len(m),*[len(np.unique(x[m])) for x in (u,v,i)],(q[m]>0).sum(),(q[m]<0).sum())
    for s,k in (("positive",pre>0),("negative",pre<0),("zero",pre==0),("missing",~np.isfinite(pre))):
        counts(s,np.flatnonzero(k))
    counts("linked",jj)
    counts("outside",np.setdiff1d(np.flatnonzero(np.isfinite(pre)),jj))
    if not len(jj):
        return
    a,b = pairs.T
    assert (i[a]==i[b]).all() and (q[a]==q[b]).all() and np.unique(jj).size==len(jj)
    assert np.all(np.diff(np.sort(np.stack([u[a],v[a],u[b],v[b]]),axis=0),axis=0)>0)
    print("linked",len(a),fmt(abs(pre[a]+pre[b]).mean()/2,abs(pre[a]+pre[b]).max()/2))
    # 仅在按事前条件确定配对后观察后段。
    g,p = segments(d)
    fields = {"Before":prev,"Open":records(op,0),"Body":records(day,0),
              "Gap":records(g,0),"Post":records(p,0)}
    joint = np.isfinite(np.stack(list(fields.values()))[:,:,jj,:]).all(axis=(0,1,3))
    both = joint.reshape(-1,2).all(axis=1)
    selected = np.repeat(both,2)
    counts("joint",jj[selected])
    print("loss link",len(a),both.sum(),(i[a]+1>=len(h["close"])).sum(),joint.sum())
    for nm,val in fields.items():
        for key,f in zip(("Raw","Net"),val):
            ok = np.isfinite(f[jj]).all(axis=1)
            print("totals",nm+key,*np.isfinite(f[jj]).sum(axis=0),ok.sum(),ok.reshape(-1,2).all(axis=1).sum())
            if ok.any():
                report(d,i[jj],u[jj],v[jj],*f[jj].T,"each"+nm+key,annual=False,detail=False)
            if not both.any():
                continue
            for group,w in (("Main",selected),("Up",q[jj]>0),("Down",q[jj]<0),
                            ("Plus",pre[jj]>0),("Minus",pre[jj]<0)):
                if group in ("Plus","Minus") and key=="Raw":
                    continue
                r = jj[w&selected]
                if len(r):
                    report(d,i[r],u[r],v[r],*f[r].T,group+nm+key,
                           annual=nm in ("Before","Gap","Post"),detail=(nm=="Post"))
            if nm in ("Gap","Post"):
                delta = f[a,0]-f[a,1]+f[b,0]-f[b,1]
                valid = np.isfinite(delta)
                if valid.any():
                    print("link differences",nm+key,valid.sum(),
                          fmt(np.mean(delta[valid]/2),np.median(delta[valid]/2),100*(delta[valid]>0).mean()))
                lost = ~valid&(i[a]+1<len(h["close"]))
                if lost.any():
                    print("break",nm+key,lost.sum(),fmt(-delta[valid].sum()/2/lost.sum()))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
