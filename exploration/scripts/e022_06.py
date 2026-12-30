"""E022 深入 5. 同组分段检验，日内端点分开观察，分钟仅在各自日内比较。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e022_04 import timing
from .e022_05 import triples
from .event_paths import segments,report,fmt


def collect(d,ids):
    t,s = d.eligible.axes
    z = [np.full(d.eligible.shape,np.nan) for _ in range(5)]
    parts = [np.full(d.eligible.shape,np.nan) for _ in range(3)]
    rawopen = (d.daily["open"].astype(float)*d.daily["raw_close"]/d.daily["close"]).to_numpy()
    opened = mismatch = 0
    missing = []
    total = used = 0
    raw = d.daily["raw_close"].astype(float).to_numpy()
    for n,k in enumerate(ids):
        try:
            bars = d.minutes(t[k])
        except FileNotFoundError:
            missing.append(str(t[k].date()))
            continue
        ts = bars["close"].index
        h = np.array(ts.hour*60+ts.minute)
        assert len(h)==241 and h[0]==565 and (h[1:121]==np.arange(570,690)).all()
        assert (h[121:]==np.arange(780,900)).all()
        j = np.flatnonzero(d.eligible.iloc[k].to_numpy())
        assert all(f.columns.equals(s[j]) and f.index.equals(ts) for f in bars.values())
        p,v,a = [bars[f].to_numpy(float) for f in ("close","volume","amount")]
        cents = np.rint(p*100)
        valid = (np.isfinite(p+v+a)&(p>0)&(a>0)&(v>0)&(abs(cents-p*100)<=.02))
        at = np.array([866,893,896,899])-780+121
        assert (h[at]==np.array([866,893,896,899])).all()
        good = (valid[at].all(axis=0)&(np.abs(cents[-1]-raw[k,j]*100)<=.02)&
                np.isfinite(a).all(axis=0)&(a>=0).all(axis=0))
        q = cents[at][:,good]
        # 后续价格另设遮罩，不决定任何 T 日候选或匹配。
        assert (h[[0,5,-4,-1]]==[565,574,896,899]).all()
        opening = valid[0]&(abs(cents[0]-rawopen[k,j]*100)<=.02)
        closing = valid[-1]&(abs(cents[-1]-raw[k,j]*100)<=.02)
        opened += opening.sum()
        mismatch += (valid[0]&~opening).sum()
        for f,l,r,mask in zip(parts,(0,5,-4),(5,-4,-1),
                             (opening&valid[5],valid[5]&valid[-4],valid[-4]&closing)):
            f[k-1,j[mask]] = 10000*np.log(cents[r,mask]/cents[l,mask])
        total += len(j)
        used += good.sum()
        out = [10000*np.log(q[3]/q[2]),q[3]-q[2],10000*np.log(q[2]/q[0]),
               10000*np.log(q[2]/q[1]),a[-3:,good].sum(axis=0)/a[:,good].sum(axis=0)]
        for f,w in zip(z,out):
            f[k,j[good]]=w
        if (n+1)%50==0:
            print("read",n+1,total,used,flush=True)
    print("dates",len(ids),"missing",missing,"pool/usable",total,used)
    print("opening aligned",opened,"mismatch traded",mismatch)
    return z,parts


def run(d):
    panel(d)
    t,s = d.eligible.axes
    z,parts = collect(d,np.arange(20,len(t)))
    a,b,fs = timing(d,z)
    i,u,v,w = triples(d,z,match(a,b,fs,1),fs)
    q = np.sign((z[0]+z[3])[i,u])
    assert len(i)==1454
    g,p = segments(d)
    series = {}
    keep = np.ones(len(i),bool)
    for title,f in zip(("gap","first5","middle","last3","post"),[g]+parts+[p]):
        x,y,h = [q*f[i,j] for j in (u,v,w)]
        ok = np.isfinite(x+y+h)
        print(title,"own",*[np.isfinite(j).sum() for j in (x,y,h)],fmt(*[np.nanmean(j) for j in (x,y,h)]),
              "all3",ok.sum(),fmt(*[j[ok].mean() for j in (x,y,h)]))
        series[title]=(x,y,h)
        keep &= ok
    print("all",keep.sum(),*[s[j[keep]].nunique() for j in (u,v,w)],t[i[keep]].nunique())
    if not keep.any():
        return
    diff = np.array(series["first5"])+series["middle"]+series["last3"]-np.array(series["post"])
    print("max decomposition difference bp",np.max(abs(diff[:,keep])))
    for title,(x,y,h) in series.items():
        for key,j,f in (("late",u,x),("early",v,y)):
            report(d,i[keep],j[keep],w[keep],f[keep],h[keep],title+" "+key,
                   own=False,annual=title in ("first5","middle"),detail=title!="gap")


if __name__=="__main__":
    run(load(raw=True,industry=True))
