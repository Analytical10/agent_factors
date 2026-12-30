"""E005 深入 1. 另取日期，用全正五分钟窗对照笔数、金额和每笔规模。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import paired,panel
from .e005_01 import groups


def run(d):
    panel(d)
    days = d.eligible.index[1::5]
    rows,missing,bad,invalid = [],[],0,0
    for no,t in enumerate(days):
        try:
            bars = d.minutes(t,extra=("count",))
        except FileNotFoundError:
            missing.append(str(t.date()))
            continue
        codes = bars["close"].columns
        y,v,a,c = [bars[k].to_numpy(float) for k in ("close","volume","amount","count")]
        bad += int(np.isnan(y).all(axis=0).sum())
        traded = np.isfinite(y)&(y>0)&np.isfinite(a)&(a>0)&np.isfinite(v)&(v>0)
        count_ok = np.isfinite(c)&(c>0)&(c==np.rint(c))&(c<=v)
        invalid += int((traded[1:]&~count_ok[1:]).sum())
        for label,idx in groups(bars["close"].index):
            window = idx[:,None]+np.arange(-2,3)
            active = traded[window].all(axis=1)
            ok = active&count_ok[window].all(axis=1)
            n = ok.sum(axis=0)
            q = pd.DataFrame({"t":t,"s":codes,"g":label,"slots":len(idx),
                              "active":active.sum(axis=0),"ok":n})
            for tag,x in (("amount",a),("count",c)):
                z = np.where(ok[:,None,:],x[window],1.)
                # 中心份额，并用对数均值差分解额差。
                share = z[:,2,:]/z.sum(axis=1)
                logs = np.log(z)
                diff = (5*logs[:,2,:]-logs.sum(axis=1))/4
                for key,val in (("share",share),("log",diff)):
                    q[tag+key] = np.where(ok,val,0).sum(axis=0)/np.where(n>0,n,np.nan)
            rows.append(q)
        if no==0 or (no+1)%60==0:
            print("days",no+1,t.date(),bad,invalid,flush=True)
    print("missing",missing,"bad",bad,"invalid count traded continuous",invalid)
    frame = pd.concat(rows,ignore_index=True)
    for label,q in frame.groupby("g",sort=False):
        print(label,"slots positive usable",q.slots.sum(),q.active.sum(),q.ok.sum())
        for name in ("amount","count"):
            x = q[name+"share"]
            paired(q.t,q.s,x,(1-x)/4,label+" "+name)
        z = q.amountlog-q.countlog
        print("100 log amount,count,size",100*q.amountlog.mean(),100*q.countlog.mean(),100*z.mean(),
              "annual size", (100*z.groupby(q.t.dt.year).mean()).round(3).tolist())


if __name__=="__main__":
    run(load())
