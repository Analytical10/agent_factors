"""E041 深入 1。09:25 成交核对和开市后前收一档频差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,cents,valid_count,Book
from .e041_01 import aligned,profile


def center(d):
    return 100.*(d==0)-50.*(abs(d)==1)


def opening(m,op):
    (c,pc),(o,po),(h,ph),(l,pl) = [cents(m[key][:6]) for key in ("close","open","high","low")]
    v,a,n = (m[key][:6] for key in ("volume","amount","count"))
    pos,zero = valid_count(v,a,n)
    priced = pc&po&ph&pl&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    valid = pos&priced&((n>1)|(h==l))
    trade = (np.isfinite(v[0]+a[0])&(v[0]>0)&(a[0]>0))
    basic = trade&pc[0]&(c[0]==op)
    w = np.divide(a[0]*100,v[0],out=np.full_like(v[0],np.nan),where=trade)
    strict = basic&valid[0]&(h[0]==l[0])&(abs(w-c[0])<=.02)&(v[0]==np.rint(v[0]))
    return c,o,valid,zero,trade,basic,strict


def run(d):
    panel(d)
    ref,op,ready,masks = aligned(d)
    days = range(2,len(ready),4)
    print("counts",len(days),[int(z[list(days)].sum()) for z in masks])
    book = Book(d)
    tally = np.zeros(13,np.int64)
    missing = []
    for ix,k in enumerate(days,1):
        try:
            ids,m = grid(d,k,("open","high","low","count"))
        except FileNotFoundError:
            missing.append(str(d.eligible.index[k].date()))
            continue
        s = ready[k,ids]
        a,p = op[k,ids],ref[k,ids]
        c,o,valid,zero,trade,basic,strict = opening(m,a)
        first = s&strict&valid[1]
        common = s&strict&valid[1:].all(axis=0)
        fine = common&(p>=2000)&np.isin(p%5,(2,3))
        flat = s&(p==a)
        tally += [q.sum() for q in (s,s&zero[0],s&trade,s&basic,s&basic&valid[0],
                                  s&strict,first,common,fine,flat,flat&zero[0],flat&basic,flat&strict)]
        for key,w in (("daily",s),("trade",s&basic),("strict",s&strict),("zero",s&zero[0])):
            profile(book,k,ids[w],p[w],a[w],key,False)
        for key,w in (("all",common),("fine",fine)):
            if not w.any():
                continue
            base = center(a[w]-p[w])
            for name,price in (("call",a),("open",o[1]),("end",c[1]),("late",c[5])):
                profile(book,k,ids[w],p[w],price[w],key+name,False)
                if name!="call":
                    book.add(key+name+"drop",k,ids[w],base,center(price[w]-p[w]))
                    g = w&flat
                    if g.any():
                        book.add(key+name+"stay",k,ids[g],100.*(price[g]==p[g]))
        if ix%80==0:
            print("read",ix,len(days),tally.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("audit all,zero,positive,price,countOHLC,strict,first,common,fine,flat,flatZero,flatPrice,flatStrict")
    print("tally",tally.tolist())
    book.show(annual=[u for u in book.records if not u.endswith("two")],
              detail=[u for u in book.records if u.endswith(("one","drop"))])


if __name__=="__main__":
    run(load(raw=True))
