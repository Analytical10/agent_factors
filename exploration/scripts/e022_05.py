"""E022 深入 4. 末段和早段两类跳变对同一平稳对照。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match
from .e022_01 import collect
from .e022_04 import timing
from .event_paths import segments,report,fmt
from .e020_02 import residual


def triples(d,z,idx,fs):
    i,u,v = idx
    assert len(i)==1740
    m,tick,prior,early,share = z
    price = d.daily["raw_close"].astype(float)
    steady = (price>=5)&(abs(m)<=5)&(abs(early)<=5)
    g,px,A,L = (np.asarray(f,float) for f,_ in fs[1:])
    before = g-m-early
    for f in (before,px,A,L):
        steady &= np.isfinite(f)
    print("flat",shape(steady))
    control = steady.to_numpy()
    held = np.zeros(len(price.columns),int)
    result = []
    for k in np.unique(i):
        avail = np.flatnonzero((i==k)&(held[u]<=k)&(held[v]<=k))
        a,b = u[avail],v[avail]
        c = np.flatnonzero(control[k]&(held<=k))
        cost = np.zeros((len(a),len(c)))
        for f,w in [(before,60),(px,.70),(A,.30),(L,.50)]:
            gap = abs((f[k,a,None]+f[k,b,None])/2-f[k,c])/w
            cost += np.where(gap<=1,gap,np.inf)
        x,y = np.where(np.isfinite(cost))
        for h in np.argsort(cost[x,y],kind="stable"):
            p,q,r = a[x[h]],b[x[h]],c[y[h]]
            if max(held[p],held[q],held[r])<=k:
                assert len(set([p,q,r]))==3
                held[p]=held[q]=held[r]=k+2
                result.append((k,p,q,r))
    return np.asarray(result,dtype=int).reshape(-1,4).T


def run(d):
    panel(d)
    t,s = d.eligible.axes
    z = collect(d,np.arange(20,len(t)))
    a,b,fs = timing(d,z)
    i,u,v,w = triples(d,z,match(a,b,fs,1),fs)
    print("triples",len(i),*[s[j].nunique() for j in (u,v,w)],t[i].nunique(),"tail",(i+1>=len(t)).sum())
    if not len(i):
        return
    net = z[0]+z[3]
    q = np.sign(net[i,u])
    for name,f in [("pre",np.asarray(fs[1][0])-net),("net",net),("prior27",z[2]-z[3]),
                   ("share",z[4]*100),("ln amount",np.asarray(fs[4][0]))]:
        print(name,fmt(*[np.mean(f[i,j]*(q if name in ["pre","net","prior27"] else 1)) for j in (u,v,w)]))
    sec = d.daily["industry"].to_numpy()
    g,p = segments(d)
    for title,Z in (("raw gap",g),("raw post",p),("adj gap",residual(g,sec)),("adj post",residual(p,sec))):
        x,y,h = [q*Z[i,j] for j in (u,v,w)]
        keep = np.isfinite(x+y+h)
        print(title,"own",*[int(np.isfinite(j).sum()) for j in (x,y,h)],fmt(*[np.nanmean(j) for j in (x,y,h)]))
        print("two-side",[(int(np.isfinite(j-h).sum()),round(float(np.nanmean(j-h)),3)) for j in (x,y)])
        print(title,"all3",keep.sum(),*[s[j[keep]].nunique() for j in (u,v,w)],t[i[keep]].nunique())
        for key,j,k,f,l in (("late",u,w,x,h),("early",v,w,y,h),("timing",u,v,x,y)):
            report(d,i[keep],j[keep],k[keep],f[keep],l[keep],title+" "+key,own=False,
                   annual=title.endswith("post"),detail=title.endswith("post"))


if __name__=="__main__":
    run(load(raw=True,industry=True))
