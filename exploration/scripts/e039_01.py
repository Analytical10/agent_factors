"""E039。午间重新开市的首价差，与同日价格路径及下一交易日的关系。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count,Book
from .daily_pairs import match,balance
from .event_paths import logbp,report,paths,segments
from .missing_legs import loss


def clocks(m):
    # 每一列是同一个股日。首列时段指午休前末价和午后开价，单独计价差。
    t = np.array([121,31,91,181])
    pos,_ = valid_count(*(m[name][np.r_[t-1,t]] for name in ("volume","amount","count")))
    last,left = cents(m["close"][t-1])
    (c,c0),(o,o0),(h,h0),(l,l0) = [cents(m[k][t]) for k in ("close","open","high","low")]
    good = c0&o0&h0&l0&(l<=np.minimum(c,o))&(h>=np.maximum(c,o))
    ready = left&pos[:4]&pos[4:]&good
    single = m["count"][t]==1
    one_bad = ready&single&(h!=l)
    ready &= ~one_bad
    jump = np.where(ready,10000*np.log(np.where(ready,o,1)/np.where(ready,last,1)),np.nan)
    ticks = np.where(ready,o-last,np.nan)
    return ready,last,o,c,jump,ticks,(ready&single).sum(),one_bad.sum()


def gather(d,start,step):
    days = list(range(start,len(d.eligible),step))
    total = np.zeros(9,np.int64)
    book = Book(d)
    missing = []
    nonaligned = 0
    nshape = d.eligible.shape
    before,jump,ticks,end = [np.full(nshape,np.nan) for _ in range(4)]
    for h,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        ok,left,o,c,r,dist,single,bad = clocks(m)
        shared = ok.all(axis=0)
        total += np.array([len(ids),*ok.sum(axis=1),shared.sum(),single,bad,not shared.any()],np.int64)
        big = (abs(r)>=20)&(abs(dist)>=2)
        for name,x in (("abs",abs(r)),("multi",100.*(abs(dist)>=2)),("big",100.*big)):
            z = x[:,shared]
            if shared.any():
                book.add(name,k,ids[shared],z[0],z[1:].mean(axis=0))
                for j,stamp in enumerate(("10","11","14"),1):
                    book.add(name+stamp,k,ids[shared],z[0],z[j])
        close = d.daily['raw_close'].iloc[k,ids].to_numpy(float)
        aligned = abs(close-m['close'][-1])<=.0002
        nonaligned += int((ok[0]&~aligned).sum())
        w = ok[0]&aligned
        ix = ids[w]
        before[k,ix] = left[0,w]/100
        jump[k,ix] = r[0,w]
        ticks[k,ix] = dist[0,w]
        end[k,ix] = 10000*np.log(c[0,w]/left[0,w])
        if h%120==0:
            print("read",h,len(days),total.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("audit n,noon,ten,eleven,two,common,one,onebad,empty",total.tolist())
    print("noon not aligned",nonaligned)
    book.show(annual=tuple(book.records),detail=("abs","multi","big"))
    return before,jump,ticks,end


def candidates(d,data):
    h = d.daily
    before,jump,ticks,end = data
    amplitude = logbp(h["high"],h["low"]).shift().rolling(20).mean()
    A = amplitude.where(amplitude>0).to_numpy()
    sector = h["industry"].to_numpy()
    raw = h["raw_close"].astype(float).to_numpy()
    after = 10000*np.log(raw/before)
    day = logbp(h["close"],h["open"]).to_numpy()
    am = day-after
    good = (np.isfinite(before+jump+ticks+end+A+am+after)&pd.notna(sector)&(raw>0))
    event = good&(abs(jump)>=20)&(abs(ticks)>=2)
    ctrl = good&(abs(jump)<=5)
    fs = [(np.log(before),.60),(np.log(A),.30),(am,70.),(after,70.)]
    print("noon",np.isfinite(jump).sum(),"multi",(abs(ticks)>=2).sum(),"sized",
          ((abs(jump)>=20)&(abs(ticks)>=2)).sum())
    for tag,x in (("ready",good),("event",event),("ctrl",ctrl)):
        print("sides",tag,x.sum(),x.any(axis=0).sum(),x.any(axis=1).sum())
    return event,ctrl,fs,sector,am,after


def prices(d,data,am,after,i,u,v):
    if not len(i):
        print("no matches")
        return
    h = d.daily
    before,jump,ticks,end = data
    sign = np.sign(jump[i,u])
    prior = logbp(h["close"],h["open"]).shift().to_numpy()
    overnight = logbp(h["open"],h["preclose"]).to_numpy()
    print("paired signs",len(i),(sign>0).sum(),(sign<0).sum())
    for name,z in (("prior",prior),("early",overnight),("am",am),("lunch",jump),("first",end-jump),
                   ("late",after-end),("fromOpen",after-jump),("pm",after)):
        report(d,i,u,v,sign*z[i,u],sign*z[i,v],name,annual=name in ("prior","first","pm"),detail=False)
    g,p = segments(d)
    paths(d,i,u,v,sign,parts=(g,p),groups=(("up",sign>0),("down",sign<0)),
          info=(("price",before),("ticks",abs(ticks)),("size",np.log(h["float_mv"].where(h["float_mv"]>0)).to_numpy())))
    loss(d,i,u,v,sign,g,"gap")
    loss(d,i,u,v,sign,p,"post")


def run(d):
    panel(d)
    data = gather(d,20,2)
    event,ctrl,fs,sector,am,after = candidates(d,data)
    i,u,v = match(event,ctrl,fs,block=1,equal=sector)
    assert not len(i) or np.all(sector[i,u]==sector[i,v])
    if len(i):
        balance(i,u,v,[("priceLog",fs[0][0]),("ALog",fs[1][0]),("am",am),("pm",after)])
    prices(d,data,am,after,i,u,v)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
