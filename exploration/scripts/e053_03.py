"""E053 深入 1。最大五分钟段外的价格分解和前置路径对照。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e045_01 import days,active
from .e050_01 import bp
from .e053_01 import S,features,setup,observe
from .daily_pairs import match
from .event_paths import segments,report


def scan(d,dates):
    z,q,base = features(d)
    op,hi,lo,cl,good = days(d)
    keys = ("major","strength","runner","time","pm","pre","after","rss","rest","off",
            "turn","last30","last3","hit","share","start","interval","end","edges")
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
        start = sign*bp(o[S[0],j],op[k,v])
        interval = sign*bp(o[S[22],j],c[S[21]+4,j])
        end = sign*bp(cl[k,v],c[S[-1]+4,j])
        left = np.delete(S,[21,43])+4
        right = np.delete(S,[0,22])
        assert len(left)==len(right)==42 and np.array_equal(left+1,right)
        edges = sign*bp(o[right][:,j],c[left][:,j]).sum(axis=0)
        assert np.allclose(start+interval+end+edges,off,atol=1e-8)
        for key,data in zip(keys,(main,abs(main),runner,pos+1,100.*(a>120),pre,after,rss,
                                  rest,off,turn,last30,last3,100.*(runner==abs(main)),share,start,interval,end,edges)):
            z[key][k,v] = data
        total += [len(ids),base[k,ids].sum(),first.sum(),valid.sum(),(main<=-80).sum(),
                  (main>=80).sum(),(runner==abs(main)).sum()]
        if seq%100==0:
            print("read",seq,len(dates),total.tolist(),flush=True)
    print("days",len(dates),missing)
    print("tally",total.tolist())
    return z,q


def changes(d,base,tight,z,q):
    def maps(idx,left):
        i,u,v = idx
        return dict(zip(zip(i,u if left else v),v if left else u))
    gap,post = segments(d)
    for side,left in (("fixedA",True),("fixedB",False)):
        p,alt = maps(base,left),maps(tight,left)
        keys = sorted(set(p)&set(alt))
        if not keys:
            print("held",side,0)
            continue
        i,k = np.array(keys,int).T
        u = np.array([p[t] for t in keys])
        v = np.array([alt[t] for t in keys])
        print("held",side,len(i),int((u==v).sum()),len(np.unique(k)),len(np.unique(i)))
        for name,f in [("gap",gap),("post",post),
              ("start",z["start"]),("past",z["past"]),("rss",z["rss"]),("off",z["off"])]:
            ok = np.isfinite(f[i,k]+f[i,u]+f[i,v])
            if not ok.any():
                continue
            t,a,b,c = i[ok],k[ok],u[ok],v[ok]
            x,y,h = f[t,a],f[t,b],f[t,c]
            old,new = ((x-y,x-h) if left else (y-x,h-x))
            assert (q[t,a]==q[t,b]).all() and (q[t,a]==q[t,c]).all()
            if name in ("gap","post"):
                new,old = new*q[t,a],old*q[t,a]
            report(d,t,a,c,new,old,side+name,detail=name in ("gap","post"),annual=name in ("gap","post"))


def run(d):
    panel(d)
    z,q = scan(d,range(1,len(d.eligible),2))
    a,b,fs,equal = setup(z,q)
    x = [(z["start"],60),(z["past"],250),(z["rss"],40)]
    base = match(a,b,fs,1,equal=equal)
    tight = match(a,b,fs+x,1,equal=equal)
    for name,idx in (("base",base),("tight",tight)):
        print("compare",name)
        i,u,v = idx
        for key in ("start","interval","end","edges"):
            f = z[key]
            report(d,i,u,v,f[i,u],f[i,v],"split "+key,annual=True,detail=True)
        for key in ("start","past","rss"):
            f = z[key]
            print("absdiff",name,key,round(abs(f[i,u]-f[i,v]).mean(),3))
        observe(d,idx,z,q)
    print("compare held")
    changes(d,base,tight,z,q)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
