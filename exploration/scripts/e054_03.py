"""E054 深入 1。基准原有位置和换日比例的交叉核算，成交额与成交手数。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book
from .e054_02 import add,inputs


def cross(d,book,name):
    i,j,x,y,out,mid,pairs = inputs(d.daily[name])
    (a,b),(u,v) = pairs
    print("valid",name,len(i),len(np.unique(i)),len(np.unique(j)))
    leave,enter = out>=2*mid,y>=2*mid
    states = (("all",i>=0),("leave",leave&~enter),("enter",enter&~leave),
              ("both",leave&enter),("none",~leave&~enter))
    for side,q in (("H",1),("L",-1)):
        def event(f,g):
            return 2*f>=3*g if q>0 else 3*f<=2*g
        common = ~event(y,a)&~event(y,u)
        def switched(g,h):
            p,r = event(x,g),event(x,h)
            return 100.*(p!=r),100.*(r&~p),100.*(p&~r)
        tables = [switched(a,b),switched(a,a*(v/u)),switched(u,u*(b/a)),switched(u,v)]
        for state,mask in states:
            m = mask&common
            key = name[0]+side+state
            if not m.any():
                print("empty",key)
                continue
            ix,jx = i[m],j[m]
            print("changes",key,len(ix),*[int(arr[m].sum()/100) for t in tables for arr in t])
            for k,kind in enumerate(("diff","new","lost")):
                aa,am,ma,mm = [t[k][m] for t in tables]
                level = .5*((aa-ma)+(am-mm))
                motion = .5*((aa-am)+(ma-mm))
                assert np.array_equal(level+motion,aa-mm)
                if not k:
                    add(book,key+"atA",ix,jx,aa,am)
                    add(book,key+"atM",ix,jx,ma,mm)
                add(book,key+kind+"Level",ix,jx,level)
                add(book,key+kind+"Move",ix,jx,motion)


def run(d):
    panel(d)
    book = Book(d)
    for name in ("amount","volume"):
        cross(d,book,name)
    basic = tuple(k for k in book.records if k.endswith(("atA","atM","diffMove","diffLevel")))
    book.show(annual=basic,detail=tuple(k for k in basic if k.endswith(("diffMove","diffLevel"))))


if __name__=="__main__":
    run(load())
