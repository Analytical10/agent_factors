"""E006 深入 1. 同股、同方向、相近距离的整元与半元局部极值。"""
import numpy as np
from exploration.data import load
from .e006_01 import prices
from .paired import paired,panel,shape


def run(d):
    panel(d)
    days,codes = d.eligible.axes
    o,h,l,p,c = prices(d)
    target = 50*((o+25)//50)
    dist = target-o
    A = np.log(d.daily["high"].astype(float)/d.daily["low"]).shift().rolling(20).mean()
    candidates = ((target>0)&(dist.abs()>=5)&(dist.abs()<=24)&(dist.abs()+2<=.03*o)
                  &((target-p).abs()>2)&(A>0))
    valid = (h>=o)&(l<=o)&(h>=c)&(l<=c)
    print("ready",shape(candidates),"failed",shape(candidates&~valid))
    whole = (target%100==0).to_numpy()
    for sign in (1,-1):
        take = (candidates&(dist*sign>0)).to_numpy()
        print("direction",sign,"whole half",int((take&whole).sum()),int((take&~whole).sum()))
        features = [(dist.to_numpy(),3.),(np.log(o.to_numpy()),.25),(np.log(A.to_numpy()),.30)]
        slots = take.copy()
        rows = []
        for i in range(len(days)):
            past = np.arange(i-1,max(i-121,-1),-1)
            j = np.flatnonzero(take[i])
            if not len(past) or not len(j):
                continue
            ix = np.ix_(past,j)
            loss = np.where(slots[ix]&(whole[ix]!=whole[i,j]),0.,np.inf)
            for f,w in features:
                z = abs(f[ix]-f[i,j])/w
                loss += np.where(z<=1,z,np.inf)
            col = np.where(np.isfinite(loss.min(axis=0)))[0]
            k = past[loss.argmin(axis=0)[col]]
            names = j[col]
            slots[k,names] = False
            slots[i,names] = False
            rows.extend(zip(np.full(len(names),i),k,names))
        i,k,j = np.asarray(rows,dtype=int).T
        late = whole[i,j]
        u,v = np.where(late,i,k),np.where(late,k,i)
        print("unique dates",len(np.unique(u)),len(np.unique(v)),"mean x minus y",
              [(f[u,j]-f[v,j]).mean() for f,w in features])
        edge = (((h if sign>0 else l)-target)*sign).where(valid).to_numpy()
        x,y = edge[u,j],edge[v,j]
        ok = np.isfinite(x)&np.isfinite(y)
        print("pairs",len(i),"lost",len(i)-ok.sum())
        for z in (x[ok],y[ok]):
            print("five",*[int((z==b).sum()) for b in range(-2,3)])
        for w in (1,2):
            def excess(z):
                return (z==0).astype(float)-(abs(z)==w)/2
            a,b = excess(x[ok]),excess(y[ok])
            paired(days[i[ok]],codes[j[ok]],a,b,"excess "+str(w),annual=w==1)
            if w==1:
                for order in (True,False):
                    g = late[ok]==order
                    print("whole later",order,g.sum(),100*(a-b)[g].mean())


if __name__=="__main__":
    run(load(raw=True))
