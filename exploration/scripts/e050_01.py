"""E050。午间价与收盘靠近，下午多数分钟在两端同一侧时的次日路径。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e045_01 import active,days
from .e046_01 import count,decompose
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report


def bp(x,y):
    return 10000*np.log(np.where(x>0,x,1)/np.where(y>0,y,1))


def sample(d,dates):
    op,hi,lo,cl,valid = days(d)
    keys = ("below","above","pm","am","ampPM","low","high","avg","late","final","live","ties","mid")
    z = {k:np.full(op.shape,np.nan) for k in keys}
    tally = np.zeros(7,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        full,ok,o,c,h,l = active(m)
        p = slice(121,238)
        live = ok[p].sum(axis=0)
        ready = valid[k,ids]&ok[120]&ok[-1]&(cl[k,ids]==c[-1])&(live>=105)
        noon,end = c[120],c[-1]
        x,y = np.minimum(noon,end),np.maximum(noon,end)
        below = ((c[p]<x)&ok[p]).sum(axis=0)
        above = ((c[p]>y)&ok[p]).sum(axis=0)
        ties = ((c[p]==noon)&ok[p]).sum(axis=0)
        low = np.where(ok[p],l[p],np.inf).min(axis=0)
        high = np.where(ok[p],h[p],-np.inf).max(axis=0)
        avg = np.where(ok[p],bp(c[p],noon),0.).sum(axis=0)/np.maximum(live,1)
        pm = bp(end,noon)
        am = bp(noon,op[k,ids])
        late = np.where(ok[210],bp(end,c[210]),np.nan)
        final = np.where(ok[237],bp(end,c[237]),np.nan)
        keep = ready&(abs(pm)<=30)
        tally += [len(ids),ok[120].sum(),ready.sum(),keep.sum(),(keep&(below>=78)).sum(),
                  (keep&(above>=78)).sum(),(keep&(live==117)).sum()]
        for name,a in zip(keys,(below,above,pm,am,bp(high,low),bp(low,noon),bp(high,noon),
                                avg,late,final,live,ties,noon/100)):
            z[name][k,ids[keep]] = a[keep]
        if seq%100==0:
            print("read",seq,len(dates),tally.tolist(),flush=True)
    print("days",len(dates),missing)
    print("counts",tally.tolist())
    return z


def setup(d,z):
    h = d.daily
    cl,op,v,raw = (h[k].astype(float) for k in ("close","open","amount","raw_close"))
    change = logbp(cl/raw,(cl/raw).shift()).abs()
    amp = logbp(h["high"],h["low"])
    def log(x):
        return np.log(x.where(x>0)).to_numpy()
    z.update({"gapT":logbp(op,cl.shift()).to_numpy(),"net":logbp(cl,cl.shift()).to_numpy(),
              "prior":logbp(cl.shift(),cl.shift(6)).to_numpy(),"hist":log(amp.shift().rolling(20).mean()),
              "size":log(h["float_mv"].astype(float).shift()),"amp":amp.to_numpy(),
              "amount":log(v/v.shift().rolling(20).median()),"price":log(raw.shift())})
    fs = [(z[k],w) for k,w in (("gapT",60),("am",80),("pm",15),("ampPM",80),("hist",.45),("amount",.55))]
    valid = (change.to_numpy()<=.1)&np.isfinite(sum(x for x,_ in fs))
    a = valid&(z["below"]>=78)
    b = valid&(z["above"]>=78)
    direction = np.sign(z["am"])
    print("valid,below,above",count(valid),count(a),count(b))
    for k in (1,-1,0):
        print("morning",k,count(a&(direction==k)),count(b&(direction==k)))
    return a,b,direction,fs


def losses(i,u,v,mask,x,name):
    tail = mask&(i+1>=len(x))
    take = mask&~tail
    if not take.any():
        return
    a,b = x[i[take],u[take]],x[i[take],v[take]]
    ok1,ok2 = np.isfinite(a),np.isfinite(b)
    miss = int((~ok1).sum()+(~ok2).sum())
    parts = [take.sum(),(~ok1&ok2).sum(),(ok1&~ok2).sum(),(~ok1&~ok2).sum(),tail.sum(),miss]
    print("missing",name,*map(int,parts),round((b[ok2].sum()-a[ok1].sum())/miss,3) if miss else None)


def observe(d,idx,z,q):
    i,u,v = idx
    print("matches",len(i))
    if not len(i):
        return
    assert (z["below"][i,u]>=78).all() and (z["above"][i,v]>=78).all()
    assert np.array_equal(q[i,u],q[i,v])
    balance(i,u,v,[(a,z[a]) for a in ("gapT","am","pm","ampPM","hist","amount","price","size","late","final")])
    for key,f in z.items():
        report(d,i,u,v,f[i,u],f[i,v],key,annual=key in ("avg","pm","late","final","net","prior"),detail=False)
    parts = segments(d)
    groups = tuple((label,q[i,u]==k) for label,k in (("up",1),("down",-1),("flat",0)) if (q[i,u]==k).any())
    ok = paths(d,i,u,v,1,parts=parts,groups=groups)
    for tag,values in zip(("gap","post"),parts):
        for name,mask in (("all",np.ones(len(i),bool)),)+groups:
            losses(i,u,v,mask,values,tag+name)
    for prefix,take in (("seen",ok),("unseen",~ok&(i+1<len(d.eligible)))):
        if take.any():
            for key in ("net","avg","ampPM","late","amount"):
                f = z[key]
                report(d,i[take],u[take],v[take],f[i[take],u[take]],f[i[take],v[take]],
                       prefix+" "+key,annual=False,detail=False)
    decompose(d,idx,np.ones(len(i)),*parts,split=False)


def run(d):
    panel(d)
    z = sample(d,range(0,len(d.eligible),2))
    a,b,q,fs = setup(d,z)
    observe(d,match(a,b,fs,1,equal=q),z,q)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
