"""E041 深入 2。另一组股票的开盘广度与本股竞价笔数。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import grid,Book
from .e041_01 import aligned,profile
from .e041_02 import opening,center


def run(d):
    panel(d)
    ref,op,ready,masks = aligned(d)
    days = range(4,len(ready),4)
    print("counts",len(days),[int(z[list(days)].sum()) for z in masks])
    even = np.array([int(code[5])%2==0 for code in d.eligible.columns])
    book = Book(d)
    tally = np.zeros(7,np.int64)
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
        live = s&strict
        call = m["count"][0]
        breadth = np.full(len(ids),9,int)
        group = even[ids]
        for side in (group,~group):
            source = live&side
            if source.sum()<250:
                continue
            r = a[source]-p[source]
            up = 3*(r>0).sum()>=2*len(r)
            dn = 3*(r<0).sum()>=2*len(r)
            assert not (up and dn)
            breadth[~side] = 1 if up else (-1 if dn else 0)
        chosen = live&(breadth!=9)
        common = chosen&valid[1]
        fine = (p>=2000)&np.isin(p%5,(2,3))
        tally += [q.sum() for q in (s,s&zero[0],s&trade,live,chosen,common,common&fine)]
        profile(book,k,ids[chosen],p[chosen],a[chosen],"total",False)
        profile(book,k,ids[common],p[common],a[common],"joint",False)
        for label,flag in (("up",breadth==1),("down",breadth==-1),("mixed",breadth==0),
                            ("few",call<=10),("many",call>=50),("mid",(call>10)&(call<50)),
                            ("fine",fine),("fineMany",fine&(call>=50)),
                            ("broadMany",(breadth!=0)&(call>=50))):
            ok = common&flag
            if not ok.any():
                continue
            profile(book,k,ids[ok],p[ok],a[ok],label,False)
            profile(book,k,ids[ok],p[ok],c[1,ok],label+"end",False)
            book.add(label+"drop",k,ids[ok],center(a[ok]-p[ok]),center(c[1,ok]-p[ok]))
            book.add(label+"counts",k,ids[ok],call[ok])
        if ix%80==0:
            print("read",ix,len(days),tally.tolist(),flush=True)
    print("days,missing",len(days),missing)
    print("tally all,zero,trade,strict,breadth,first,fine",tally.tolist())
    selected = [k for k in book.records if k.endswith(("one","curve","drop")) and "end" not in k]
    book.show(annual=selected,detail=[k for k in selected if not k.endswith("curve")])


if __name__=="__main__":
    run(load(raw=True))
