"""E052。距整元或半元一分，下一分钟的极值到达和严格越过。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import Book,grid,cents
from .e044_01 import clean


START = np.r_[7:115:3,127:235:3]
assert len(START)==72 and np.unique(START[:,None]+np.arange(3)).size==216


def rows(m,k,ids,starts,step=3):
    o,c,ok = clean(m)
    h,l = (cents(m[z])[0] for z in ("high","low"))
    old,now = starts,starts+1
    assert (old//121==(old+2)//121).all()
    both = ok[old]&ok[now]
    delta = c[now]-c[old]
    tick = both&(abs(delta)==1)
    q0 = np.sign(delta)
    line = c[now]+q0
    off = np.remainder(line+25,50)-25
    use = tick&((off==0)|(abs(off)==step))&(line-off>=50)
    i,j = np.where(use)
    x = now[i]
    y = x+1
    q = q0[i,j].astype(int)
    mark = line[i,j]
    expected = mark-off[i,j]
    distance = (q*off[i,j]/step).astype(int)
    # 负一为沿当前方向尚未到大刻度的参照线，正一为另一边。
    valid = ok[y,j]
    def furthest(t):
        return q*(np.where(q>0,h[t,j],l[t,j])-mark)
    far = furthest(y)
    last = q*(c[y,j]-mark)
    retreat = q*(np.where(q>0,l[y,j],h[y,j])-c[x,j])
    prior = np.maximum(furthest(x),furthest(x-1))
    data = {"date":k,"stock":ids[j],"minute":x,"side":q,"off":distance,
            "anchor":expected.astype(int),"earlier":100.*(prior>=0),"live":100.*valid,
            "count":m["count"][x,j],"width":h[x,j]-l[x,j],"price":c[x,j]/100}
    for label,test in (("reach",far>=0),("equal",far==0),("beyond",far>0),
                       ("close",last==0),("finish",last>0),("back",retreat<=-2),
                       ("start",q*(o[y,j]-mark)>=0)):
        data[label] = np.where(valid,100.*test,np.nan)
    data["net"] = np.where(valid,last+1,np.nan)
    return pd.DataFrame(data),np.array([both.size,both.sum(),tick.sum(),len(i),valid.sum()],np.int64)


METRICS = ("reach","equal","beyond","close","finish","back","start","net",
           "earlier","count","width","price","live")


def matches(a):
    sort = ["date","stock","anchor","side"]
    first = a.sort_values("minute",kind="stable").drop_duplicates(sort+["off"])
    g = first.pivot(index=sort,columns="off",values="minute").dropna()
    assert {-1,0,1}==set(g)
    q = g.reset_index()
    print("matched",len(g),q.stock.nunique(),q.date.nunique())
    f = first.set_index(sort+["off"])
    def take(j):
        return f.xs(j,level="off").loc[g.index].reset_index()
    return take(0),take(-1),take(1)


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
                          ("low",low),("high",~low)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,keep)
        for name,ref in (("before",u),("after",v)):
            for metric in ("reach","equal","beyond","close","finish","back"):
                add(name,metric,np.ones(len(stock),bool),ref)
    out.show(annual=tuple(out.records),detail=("reach","equal","beyond","close","finish","back",
              "net","wholeequal","halfequal","wholebeyond","halfbeyond"))


def raw(df):
    for key,z in df.groupby("off"):
        use = z.loc[z.live>0]
        print("side",int(key),len(z),z.stock.nunique(),z.date.nunique(),len(use),
              use.stock.nunique(),use.date.nunique())
        for name in ("reach","equal","beyond","close","finish","back","earlier","count"):
            print("level",int(key),name,round(use[name].mean(),5))


def run(d):
    panel(d)
    dates = range(0,len(d.eligible),3)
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
    raw(frame)
    a,b,c = matches(frame)
    record(d,a,b,c)


if __name__=="__main__":
    run(load())
