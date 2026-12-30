"""E001 深入 3. 分段统计首次见到的分钟末严格越界，保留零成交的观察限制。"""
import numpy as np
import pandas as pd
from .paired import panel,paired
from .e001_02 import ticks
from exploration.data import load


def run(d):
    panel(d)
    _,_,inner,gap,(op,hi,lo,cl,pc,k) = ticks(d)
    prev = d.eligible.shift(fill_value=False)
    count = (gap.notna()&prev).sum(axis=1)-1
    ups = ((gap>0)&prev).sum(axis=1)-1
    downs = ((gap<0)&prev).sum(axis=1)-1
    rows,missing = [],[]
    for no,day in enumerate(inner.index[inner.any(axis=1)]):
        names = inner.columns[inner.loc[day]]
        o,u,v,c,p,w,g = [x.loc[day,names].to_numpy() for x in (op,hi,lo,cl,pc,k,gap)]
        sign = np.sign(g)
        df = pd.DataFrame({"t":day,"s":names,"up":g>0,
                           "broad":np.where(g>0,ups[day],downs[day])/count[day]>=2/3,
                           "baseT":np.where(g>0,o-v>=w+1,u-o>=w+1),
                           "baseA":np.where(g>0,u-o>=w+1,o-v>=w+1)})
        try:
            bars = d.minutes(day)
        except FileNotFoundError:
            missing.append(str(day.date()))
            df["ok"] = False
            rows.append(df)
            continue
        ts = bars["close"].index
        h = ts.hour*60+ts.minute
        assert len(ts)==241 and h[0]==565 and (h[1:121]==np.arange(570,690)).all()
        assert (h[121:]==np.arange(780,900)).all()
        y,vol,amt = [bars[z].loc[:,names].to_numpy(float) for z in ("close","volume","amount")]
        trades = (vol>0)&(amt>0)&(y>0)&np.isfinite(y)&np.isfinite(vol)&np.isfinite(amt)
        price = np.rint(100*y)
        valid = ((abs(price-100*y)<=.02)&(price>=v)&(price<=u)) | ~trades
        ok = (valid.all(axis=0)&trades[0]&(price[0]==o)&(price[-1]==c)&
              trades[1:31].any(axis=0)&trades[31:121].any(axis=0)&trades[121:].any(axis=0))
        df["ok"] = ok
        z = (o-price)*sign
        for tag,cut in (("early",31),("am",121),("day",241)):
            df[tag+"T"] = (trades[1:cut] & (z[1:cut]>=w+1)).any(axis=0)
            df[tag+"A"] = (trades[1:cut] & (-z[1:cut]>=w+1)).any(axis=0)
        df["endT"] = (o-c)*sign>=w+1
        df["endA"] = (c-o)*sign>=w+1
        rows.append(df)
        if no==0 or (no+1)%150==0:
            print("days",no+1,day.date(),"usable",sum(x.ok.sum() for x in rows),flush=True)
    print("file gaps",missing)
    f = pd.concat(rows,ignore_index=True)
    for key,g in f.groupby(["up","broad"]):
        q = g[g.ok]
        print("up,broad",*key,"n/stock/day",len(g),g.s.nunique(),g.t.nunique(),
              "lost",(~g.ok).sum(),"kept",len(q),q.s.nunique(),q.t.nunique())
        for tag in ("early","am","day","end","base"):
            x,y = q[tag+"T"].astype(float),q[tag+"A"].astype(float)
            delta = 100*(x-y)
            print(tag,"rates",round(100*x.mean(),3),round(100*y.mean(),3),round(delta.mean(),3),
                  "annual",delta.groupby(q.t.dt.year).mean().round(2).tolist())
        paired(q.t,q.s,q.dayT,q.dayA,"full")
        paired(q.t,q.s,q.earlyT,q.earlyA,"early",annual=False)


if __name__=="__main__":
    run(load(raw=True))
