"""E051。相同强度的行业变动，成员同向广度与另一批股票的同期复核。"""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import report,logbp


def frame(d,parity):
    t,s = d.eligible.axes
    h = d.daily
    r = logbp(h["close"],h["preclose"]).where(d.eligible.shift(fill_value=False)).to_numpy()
    ind = h["industry"].to_numpy()
    split = np.array([int(x[5])%2==parity for x in s])
    names = np.unique(ind[pd.notna(ind)])
    labels = pd.Index(names)
    rows,work = [],{}
    print("inputs",parity,split.sum(),(~split).sum(),len(names),
          int(np.isfinite(r).sum()),int((np.isfinite(r)&pd.notna(ind)).sum()))
    for k,x in enumerate(r):
        j = labels.get_indexer(ind[k])
        usable = (j>=0)&np.isfinite(x)
        if not usable.any():
            continue
        def one(mask):
            ok = usable&mask
            n = np.bincount(j[ok],minlength=len(labels))
            sums = np.bincount(j[ok],weights=x[ok],minlength=len(labels))
            rest = ok.sum()-n
            outside = (x[ok].sum()-sums)/np.maximum(rest,1)
            avg = sums/np.maximum(n,1)-outside
            return ok,n,outside,avg,(n>=6)&(rest>=150)
        a,na,ma,xa,have = one(split)
        b,nb,mb,xb,seen = one(~split)
        for idx in np.flatnonzero(have):
            u,v = np.flatnonzero(a&(j==idx)),np.flatnonzero(b&(j==idx))
            side = np.sign(xa[idx])
            y = side*(x[u]-ma[idx])
            frac = (y>0).mean()
            valid = seen[idx]
            size = abs(xa[idx])
            gain = side*xb[idx]
            target = side*(x[v]-mb[idx])
            score = (target>0).mean() if valid else np.nan
            if size>=60:
                work[k,idx] = (u,v)
            rows.append((k,t[k].year,idx,side,size,ma[idx],na[idx],nb[idx],100*frac,
                         np.std(y),np.max(abs(y)),np.median(y),valid,
                         mb[idx] if valid else np.nan,gain if valid else np.nan,
                         score*100,100.*(gain>0) if valid else np.nan,
                         100.*(gain>=60) if valid else np.nan,
                         100.*((gain>=60)&(score>=2/3)) if valid else np.nan))
    cols = "date year sector sign scale outside nA nB breadth spread maxabs median valid control observed fraction agree strong confirm"
    f = pd.DataFrame(rows,columns=cols.split())
    print("eligible sectors",len(f),f.date.nunique(),f.sector.nunique(),int(f.valid.sum()))
    f = f.loc[f.scale>=60].copy().reset_index(drop=True)
    f["broad"] = f.breadth>=100*2/3-1e-10
    assert f[["date","sector"]].duplicated().sum()==0
    axes = SimpleNamespace(eligible=pd.DataFrame(index=t,columns=labels))
    return f,work,axes


def describe(f,work,name):
    count = [set(),set()]
    valid = f.loc[f.valid]
    for t,s in valid[["date","sector"]].itertuples(index=False,name=None):
        for group,which in zip(count,work[t,s]):
            group.update(which.tolist())
    print("group",name,len(f),len(valid),valid.date.nunique(),valid.sector.nunique(),
          *[len(z) for z in count],int((valid.sign>0).sum()))
    if len(valid):
        print("values",name,*[round(valid[k].mean(),4) for k in
              ("scale","breadth","observed","agree","strong","confirm")])


def pair(f,steps):
    cols = f[list(steps)].to_numpy()
    widths = np.array(list(steps.values()),float)
    pending,idx = {},[]
    for r in f.itertuples():
        left = pending.setdefault((r.year,r.sector,r.sign,not r.broad),[])
        best = None
        loss = np.inf
        for h in left:
            if r.date-f.at[h,"date"]>126:
                continue
            dif = abs(cols[r.Index]-cols[h])/widths
            if (dif<=1).all() and dif.sum()<loss:
                best,loss = h,dif.sum()
        if best is not None:
            left.remove(best)
            idx.append((r.Index,best) if r.broad else (best,r.Index))
        else:
            pending.setdefault((r.year,r.sector,r.sign,r.broad),[]).append(r.Index)
    a,b = np.array(idx,dtype=int).reshape(-1,2).T
    assert len(set(np.r_[a,b]))==2*len(a)
    assert np.all(abs(cols[a]-cols[b])<=widths)
    return a,b


def observe(f,work,axes,a,b,tag=""):
    print("pairs",tag or "main",len(a))
    if not len(a):
        return
    x,y = f.loc[a].reset_index(drop=True),f.loc[b].reset_index(drop=True)
    assert (x.sector==y.sector).all() and (x.sign==y.sign).all() and (x.year==y.year).all()
    assert x.broad.all() and not y.broad.any()
    last = np.maximum(x.date,y.date).to_numpy()
    first = np.minimum(x.date,y.date).to_numpy()
    codes = x.sector.to_numpy(int)
    keep = (x.valid&y.valid).to_numpy()
    print("dates",tag or "main",len(np.unique(np.r_[first,last])),int((x.date>y.date).sum()),
          len(np.unique(first)),len(np.unique(last)),int(keep.sum()))
    describe(x.loc[keep],work,tag+"broadPair")
    describe(y.loc[keep],work,tag+"narrowPair")
    def row(name,col,take=None,early=False,detail=True):
        use = np.ones(len(x),bool) if take is None else take
        if not use.any():
            return
        report(axes,(first if early else last)[use],codes[use],codes[use],
               x[col].to_numpy(float)[use],y[col].to_numpy(float)[use],
               tag+name,annual=True,detail=detail)
    outcomes = ("observed","fraction","agree","strong","confirm")
    for col in ("scale","outside","nA","nB","breadth","spread","maxabs","median","control",*outcomes):
        row(col,col,detail=col in outcomes)
    for col in ("observed","confirm"):
        row("old"+col,col,early=True)
    for label,take in (("up",x.sign>0),("down",x.sign<0),("later",x.date>y.date),("earlier",x.date<y.date)):
        for col in ("observed","agree","confirm"):
            row(label+col,col,take.to_numpy(),detail=False)


def run(d):
    panel(d)
    f,w,axes = frame(d,0)
    for label,z in f.groupby("broad"):
        describe(z,w,"broad" if label else "narrow")
    ids = pair(f,{"scale":15,"outside":75,"nA":3})
    observe(f,w,axes,*ids)


if __name__=="__main__":
    run(load(industry=True))
