"""E053。同等开收实体和五分钟最大位移，最大段逆向与同向的次日路径。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e045_01 import days,active
from .e046_01 import count,decompose
from .e050_01 import bp
from .daily_pairs import match,balance
from .event_paths import report,segments,paths,logbp
from .missing_legs import loss


S = np.r_[6:116:5,126:236:5]
assert len(S)==44 and np.unique(S[:,None]+np.arange(5)).size==220


def features(d):
    h = d.daily
    op,cl,raw,v = (h[k].astype(float) for k in ("open","close","raw_close","amount"))
    amp = logbp(h["high"],h["low"])
    body = logbp(cl,op).to_numpy()
    q = np.sign(body)
    def log(x):
        return np.log(x.where(x>0)).to_numpy()
    z = {"body":abs(body),"gapT":q*logbp(op,cl.shift()).to_numpy(),"amp":amp.to_numpy(),
         "hist":log(amp.shift().rolling(20).mean()),"relative":log(v/v.shift().rolling(20).median()),
         "price":log(raw.shift()),"size":log(h["float_mv"].astype(float).shift()),
         "prior":q*logbp(cl.shift(),cl.shift(2)).to_numpy(),
         "past":q*logbp(cl.shift(),cl.shift(6)).to_numpy(),
         "lastDist":q*logbp(h["high"].where(q>0,h["low"]),cl).to_numpy()}
    chg = logbp(cl/raw,(cl/raw).shift()).abs().to_numpy()
    valid = (chg<=.1)&(z["body"]>=100)&(z["body"]<400)
    return z,q,valid


def scan(d,dates):
    z,q,base = features(d)
    op,hi,lo,cl,good = days(d)
    keys = ("major","strength","runner","time","pm","pre","after","rss","rest","off",
            "turn","last30","last3","hit","share")
    for key in keys:
        z[key] = np.full(q.shape,np.nan)
    total = np.zeros(7,np.int64)
    missing = []
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        full,ok,o,c,h,l = active(m)
        first = good[k,ids]&base[k,ids]&full&ok[-1]&(cl[k,ids]==c[-1])
        valid = first&ok[S].all(axis=0)&ok[S+4].all(axis=0)
        j = np.flatnonzero(valid)
        v = ids[j]
        sign = q[k,v]
        move = sign*bp(c[S+4][:,j],o[S][:,j])
        large = abs(move)
        pos = np.argmax(large,axis=0)
        x = np.arange(len(j))
        a = S[pos]
        pre = sign*bp(o[a,j],op[k,v])
        main = move[pos,x]
        after = sign*bp(cl[k,v],c[a+4,j])
        assert np.allclose(pre+main+after,bp(cl[k,v],op[k,v])*sign,atol=1e-8)
        rss = np.sqrt((move**2).sum(axis=0))
        runner = np.partition(large,-2,axis=0)[-2]
        rest = move.sum(axis=0)-main
        off = pre+after-rest
        turn = m["amount"][a[:,None]+np.arange(5),j[:,None]].sum(axis=1)
        share = 100*turn/m["amount"][:,j].sum(axis=0)
        last30,last3 = [np.where(ok[r,j],sign*bp(cl[k,v],c[r,j]),np.nan) for r in (210,237)]
        for key,data in zip(keys,(main,abs(main),runner,pos+1,100.*(a>120),pre,after,rss,
                                  rest,off,turn,last30,last3,100.*(runner==abs(main)),share)):
            z[key][k,v] = data
        total += [len(ids),base[k,ids].sum(),first.sum(),valid.sum(),(main<=-80).sum(),
                  (main>=80).sum(),(runner==abs(main)).sum()]
        if seq%100==0:
            print("read",seq,len(dates),total.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",total.tolist())
    return z,q


def setup(z,q):
    fs = [(z[k],w) for k,w in (("body",50),("strength",40),("amp",90),
                                 ("gapT",80),("hist",.40),("relative",.65))]
    valid = np.isfinite(sum(x for x,_ in fs))
    a,b = valid&(z["major"]<=-80),valid&(z["major"]>=80)
    print("ready",count(a),count(b))
    for sign in (1,-1):
        print("side",sign,count(a&(q==sign)),count(b&(q==sign)))
    equal = q*(1+(z["pm"]>0))
    return a,b,fs,equal


def observe(d,idx,z,q):
    i,u,v = idx
    print("matched",len(i))
    if not len(i):
        return
    direction = q[i,u]
    assert (direction==q[i,v]).all() and (z["pm"][i,u]==z["pm"][i,v]).all()
    assert (z["major"][i,u]<=-80).all() and (z["major"][i,v]>=80).all()
    balance(i,u,v,[(k,z[k]) for k in ("body","strength","amp","gapT","hist","relative","price","size","time","rss","lastDist")])
    for key,val in z.items():
        report(d,i,u,v,val[i,u],val[i,v],key,detail=False,
               annual=key in ("pre","after","rest","off","prior","past","last30","last3","lastDist","rss","share"))
    g,p = segments(d)
    tags = (("up",direction>0),("down",direction<0),("am",z["pm"][i,u]==0),("pm",z["pm"][i,u]>0))
    ok = paths(d,i,u,v,direction,parts=(g,p),groups=tuple((name,m) for name,m in tags if m.any()))
    for label,f in (("gap",g),("post",p)):
        loss(d,i,u,v,direction,f,label)
    for title,m in (("seen",ok),("unseen",~ok&(i+1<len(g)))):
        if m.any():
            for name in ("strength","amp","body","relative","rss","price"):
                f = z[name]
                report(d,i[m],u[m],v[m],f[i[m],u[m]],f[i[m],v[m]],title+" "+name,annual=False,detail=False)
    decompose(d,idx,direction,g,p)


def run(d):
    panel(d)
    z,q = scan(d,range(0,len(d.eligible),2))
    a,b,fs,equal = setup(z,q)
    observe(d,match(a,b,fs,1,equal=equal),z,q)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
