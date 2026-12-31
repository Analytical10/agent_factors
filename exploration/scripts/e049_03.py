"""E049 深入 2。固定配对比较同刻及全段联合变动尺度下的相邻超出量。"""
from collections import defaultdict
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid
from .e014_01 import triples
from .e044_01 import START,clean
from .e049_01 import moments


def numbers(x):
    return " ".join(f"{z:.5f}" for z in x)


class Totals:
    def __init__(self,d):
        self.t = d.eligible.index
        self.day = np.zeros((len(self.t),7))
        self.stock = np.zeros((len(d.eligible.columns),7))
        self.sector = defaultdict(lambda:np.zeros(7))
        self.nd = 0

    def add(self,k,stock,industry,data):
        assert self.day[k,0]==0 and np.isfinite(data).all()
        self.day[k] = data.sum(axis=0)
        self.nd += len(np.unique(stock))
        np.add.at(self.stock,stock,data)
        names,g = np.unique(industry,return_inverse=True)
        agg = np.stack([np.bincount(g,weights=z) for z in data.T],axis=1)
        for sec,value in zip(names,agg):
            self.sector[sec] += value

    def show(self,key):
        hit = self.day[:,0]>0
        day,t = self.day[hit],self.t[hit]
        stock = self.stock[self.stock[:,0]>0]
        sector = np.stack(list(self.sector.values()))
        total = day.sum(axis=0)
        mon = t.to_period("M").asi8
        _,idx = np.unique(mon,return_inverse=True)
        month = np.stack([np.bincount(idx,weights=z) for z in day.T],axis=1)
        print("coverage",key,int(total[0]),len(stock),len(t),self.nd,len(sector))
        def display(name,z):
            means = z[1:]/z[0]
            print("level",key,name,int(z[0]),numbers(means[:2]))
            print("scale",key,name,numbers(means[2:]))
            for title,i in (("same",3),("all",5)):
                r = 100*np.divide(z[1:3],z[i:i+2],out=np.full(2,np.nan),where=z[i:i+2]>0)
                print("ratio",key,name,title,numbers([*r,r[0]-r[1]]))
        display("pool",total)
        for y in sorted(set(t.year)):
            display(y,day[t.year==y].sum(axis=0))
        groups = (("day",day),("month",month),("stock",stock),("sector",sector))
        for label,a in groups:
            assert np.allclose(a.sum(axis=0),total,atol=1e-5)
            gone = total-a
            for title,i in (("same",3),("all",5)):
                valid = (gone[:,i:i+2]>0).all(axis=1)
                part = gone[valid]
                diff = 100*(part[:,1]/part[:,i]-part[:,2]/part[:,i+1])
                sd = np.sqrt((len(diff)-1)*np.mean((diff-diff.mean())**2)) if len(diff)==len(a) else np.nan
                sign = (a[:,1]*total[i+1]-a[:,2]*total[i])>0
                span = (diff.min(),diff.max(),sd) if len(diff) else (np.nan,)*3
                print("delete",key,title,label,len(a),int(sign.sum()),len(diff),numbers(span))


def run(d):
    panel(d)
    dates = range(2,len(d.eligible),4)
    out = {}
    counts = np.zeros(8,np.int64)
    unique = [set() for _ in range(3)]
    missing = []
    gridpos = START[:,None]+np.arange(-1,10)
    assert (gridpos//121==gridpos[:,0,None]//121).all()
    assert len(np.unique(gridpos[:,1:]))==200
    for seq,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        aa,bb,cc = triples(d,k)
        a,b,c = np.searchsorted(ids,[aa,bb,cc])
        assert np.array_equal(ids[[a,b,c]],np.array([aa,bb,cc]))
        assert (a!=b).all() and (a!=c).all() and (b!=c).all() and len(np.unique(a))==len(a)
        op,p,ok = clean(m)
        n = m["count"]
        live = ok[gridpos].all(axis=1)
        ready = live[:,a]&live[:,b]&live[:,c]
        ii,jj = np.where(ready)
        counts += [len(ids),len(aa),ready.size,live[:,a].sum(),
                   (live[:,a]&live[:,b]).sum(),(live[:,a]&live[:,c]).sum(),len(ii),len(np.unique(jj))]
        for seen,q in zip(unique,(aa,bb,cc)):
            seen.update(q[jj].tolist())
        if not len(ii):
            continue
        t = gridpos[ii]
        cols = [v[jj,None] for v in (a,b,c)]
        x,y,z = [10000*np.diff(np.log(p[t,j]),axis=1) for j in cols]
        deep = np.minimum.reduce([n[t,j].min(axis=1) for j in cols])>=20
        regular = np.maximum.reduce([abs(v).max(axis=1) for v in (x,y,z)])<=50
        price = np.minimum.reduce([p[t[:,0],j[:,0]] for j in cols])>=1000
        am = ii<10
        cuts = [("am",am),("pm",~am),("dense",deep),("thin",~deep),
                ("calm",regular),("jump",~regular),("higher",price),("lower",~price)]
        stock = aa[jj]
        industry = d.daily["industry"].iloc[k,stock].to_numpy()
        inside = [10000*np.log(p[t[:,1:],j]/op[t[:,1:],j]) for j in cols]
        for prefix,(r,s,t0) in (("end",(x,y,z)),("body",inside)):
            q = [moments(r,s),moments(r,t0)]
            data = np.column_stack([np.ones(len(ii))]+[v[nm] for nm in ("extra","same","all") for v in q])
            for label,take in [("full",np.ones(len(ii),bool))]+cuts:
                key = prefix+label
                if key not in out:
                    out[key] = Totals(d)
                if take.any():
                    out[key].add(k,stock[take],industry[take],data[take])
        if seq%80==0:
            print("read",seq,len(dates),counts.tolist(),flush=True)
    print("days",len(dates),missing)
    print("totals",counts.tolist())
    print("unique",*[len(s) for s in unique])
    for key,result in out.items():
        result.show(key)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
