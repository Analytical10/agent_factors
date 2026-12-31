"""E041。前收价的开盘频数相对邻档是否有局部集中。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import cents,Book


def aligned(d):
    h = d.daily
    raw,close = [h[k].astype(float) for k in ("raw_close","close")]
    ref,old_ok = cents(raw.shift().to_numpy())
    mapped,ref_ok = cents((h["preclose"].astype(float)*raw/close).to_numpy())
    op,op_ok = cents((h["open"].astype(float)*raw/close).to_numpy())
    elig = d.eligible.to_numpy()
    prev = d.eligible.shift(1,fill_value=False).to_numpy()
    both = elig&prev
    good = both&old_ok&ref_ok&op_ok
    ready = good&(ref==mapped)&(ref>2)
    return ref,op,ready,(elig,both,good,ready)


def profile(book,k,ids,ref,op,prefix="",variety=True):
    if not len(ids):
        return
    delta = op-ref
    f0 = 100.*(delta==0)
    f1 = 50.*(abs(delta)==1)
    f2 = 50.*(abs(delta)==2)
    pred = (4*f1-f2)/3
    book.add(prefix+"one",k,ids,f0,f1)
    book.add(prefix+"two",k,ids,f0,f2)
    book.add(prefix+"curve",k,ids,f0,pred)
    if not variety:
        return
    inside = np.isin(ref%5,(2,3))
    for label,ok in (("low",ref<1000),("mid",(ref>=1000)&(ref<2000)),
                     ("high",ref>=2000),("round",ref%5==0),("inner",inside),
                     ("fine",inside&(ref>=2000))):
        if ok.any():
            book.add(prefix+label,k,ids[ok],f0[ok],f1[ok])
            book.add(prefix+label+"curve",k,ids[ok],f0[ok],pred[ok])


def run(d):
    panel(d)
    ref,op,ready,masks = aligned(d)
    days = range(1,len(ready),2)
    print("counts",len(days),[int(z[list(days)].sum()) for z in masks])
    book = Book(d)
    tally = np.zeros(5,np.int64)
    for k in days:
        ids = np.flatnonzero(ready[k])
        p,a = ref[k,ids],op[k,ids]
        tally += np.array([(a-p==x).sum() for x in range(-2,3)])
        profile(book,k,ids,p,a)
    print("five counts",tally.tolist())
    book.show(annual=tuple(book.records),detail=("one","curve","inner","fine","finecurve"))


if __name__=="__main__":
    run(load(raw=True))
