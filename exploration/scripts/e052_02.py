"""E052 深入 1。用此前交易日出现的可比邻线，不再要求当日三线都出现。"""
from collections import defaultdict
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid
from .e052_01 import START,rows,raw,METRICS


def previous(df):
    slots = defaultdict(lambda:[[],[]])
    items = df[["date","stock","anchor","side","earlier","minute","off","count","width"]]
    a,b,c = [],[],[]
    tally = np.zeros(4,int)
    for j,t,s,price,side,seen,m,off,n,w in items.itertuples(index=True,name=None):
        bank = slots[s,price,side,seen,m<121]
        if off:
            bank[int(off>0)].append((j,t,m,n,w))
            continue
        tally[0] += 1
        choices = []
        for z,pool in enumerate(bank):
            candidates = []
            for ix,day,clock,num,width in reversed(pool):
                elapsed = t-day
                if elapsed>120:
                    break
                if elapsed<1 or abs(m-clock)>45 or abs(w-width)>1:
                    continue
                ratio = max(n,num)/min(n,num)
                if ratio<=2:
                    loss = abs(m-clock)/45+abs(w-width)+np.log2(ratio)+elapsed/120
                    candidates.append((loss,ix,day,clock,num,width))
            if candidates:
                tally[1+z] += 1
                choices.append(min(candidates)[1:])
        if len(choices)<2:
            continue
        tally[-1] += 1
        for group,q in zip(bank,choices):
            group.remove(q)
        a.append(j)
        b.append(choices[0][0])
        c.append(choices[1][0])
    print("possible",tally.tolist())
    assert len(set(a+b+c))==3*len(a)
    g,u,v = [df.iloc[x].reset_index(drop=True) for x in (a,b,c)]
    print("matched",len(a),g.stock.nunique(),g.date.nunique())
    for name,p in (("left",u),("right",v)):
        assert ((g.date>p.date)&(g.date-p.date<=120)&(g.stock==p.stock)&(g.anchor==p.anchor)
                &(g.side==p.side)&(g.earlier==p.earlier)&((g.minute-p.minute).abs()<=45)).all()
        print("balance",name,p.date.nunique(),round((g.date-p.date).mean(),3),
              round((g.minute-p.minute).abs().mean(),3),round((g.width-p.width).abs().mean(),3),
              round(np.log(g["count"]/p["count"]).abs().mean(),3))
    return g,u,v


def record(d,a,b,c):
    out = Book(d)
    keys = np.unique(a.date)
    for k in keys:
        loc = a.date==k
        x,u,v = [z.loc[loc] for z in (a,b,c)]
        stock = x.stock.to_numpy()
        assert np.array_equal(stock,u.stock.to_numpy()) and np.array_equal(stock,v.stock.to_numpy())
        seen = ((x.live+u.live+v.live)==300).to_numpy()
        def add(prefix,name,mask,ref=None):
            y = .5*(u[name]+v[name]) if ref is None else ref[name]
            use = mask if name in ("live","earlier","count","price","width") else mask&seen
            out.add(prefix+name,k,stock[use],x[name].to_numpy()[use],y.to_numpy()[use])
        for item in METRICS:
            add("",item,np.ones(len(stock),bool))
        whole = (x.anchor%100==0).to_numpy()
        up = (x.side>0).to_numpy()
        low = (x.anchor<1000).to_numpy()
        for name,keep in (("whole",whole),("half",~whole),("up",up),("down",~up),
                          ("low",low),("high",~low),("fresh",x.earlier.to_numpy()==0),
                          ("repeat",x.earlier.to_numpy()!=0)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,keep)
        for name,ref in (("before",u),("after",v)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,np.ones(len(stock),bool),ref)
    out.show(annual=tuple(out.records),detail=("reach","equal","beyond","close","finish","back",
              "net","wholeequal","halfequal","wholebeyond","halfbeyond","freshbeyond","repeatbeyond"))


def run(d):
    panel(d)
    dates = range(1,len(d.eligible),3)
    fs = []
    total = np.zeros(5,np.int64)
    missing = []
    for j,k in enumerate(dates,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        f,count = rows(m,k,ids,START)
        total += count
        fs.append(f)
        if j%100==0:
            print("read",j,len(dates),total.tolist(),flush=True)
    frame = pd.concat(fs,ignore_index=True)
    print("days",len(dates),missing)
    print("totals",total.tolist())
    assert frame.date.is_monotonic_increasing
    raw(frame)
    a,b,c = previous(frame)
    record(d,a,b,c)


if __name__=="__main__":
    run(load())
