"""E054。相对成交量级的阈值，分离分子变化与二十日分母换日。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .minute_compare import Book


def add(book,key,i,j,x,y=None):
    x = np.asarray(x,float)
    y = np.zeros_like(x) if y is None else np.asarray(y,float)
    assert key not in book.records and len(i)>0
    assert x.shape==y.shape==i.shape==j.shape and np.isfinite(x+y).all()
    def days(v=None):
        return np.bincount(i,weights=v,minlength=len(book.t))
    def stocks(v=None):
        return np.bincount(j,weights=v,minlength=len(book.s))
    n = days()
    daily = np.column_stack((n,days(x),days(y),days(x>y)))
    cross = np.column_stack((stocks(),stocks(x-y)))
    book.records[key] = daily,cross,n


def inputs(f):
    a = f.astype(float).where(f>0)
    base = a.shift().rolling(20)
    avg = base.mean()
    med = base.median()
    shared = a.shift(2).rolling(19).median()
    i,j = np.where((a.notna()&avg.notna()&avg.shift().notna()).to_numpy())
    assert i.min()>=21
    def val(z):
        return z.to_numpy()[i,j]
    x,y,l,m = val(a),val(a.shift()),val(a.shift(21)),val(shared)
    b,c,r,s = val(avg.shift()),val(avg),val(med.shift()),val(med)
    assert np.isfinite(x+y+l+m+b+c+r+s).all()
    assert np.allclose(b*20-l+y,c*20,atol=1e-6,rtol=1e-9)
    return i,j,x,y,l,m,((b,c),(r,s))


def investigate(d,f):
    i,j,x,y,out,mid,pairs = inputs(f)
    book = Book(d)
    print("available",int(f.notna().to_numpy().sum()),len(i),len(np.unique(i)),len(np.unique(j)))
    leave,enter = out>=2*mid,y>=2*mid
    states = (("all",i>=0),("leave",leave&~enter),("enter",enter&~leave),
              ("both",leave&enter),("none",~leave&~enter))
    changes = [100*np.log(c/b) for b,c in pairs]
    def record(key,mask,a,b=None):
        add(book,key,i[mask],j[mask],a[mask],None if b is None else b[mask])
    for name,m in states:
        record(name+"abs",m,abs(changes[0]),abs(changes[1]))
        record(name+"signed",m,*changes)
    for side,q in (("H",1),("L",-1)):
        def extreme(x,b):
            return 2*x>=3*b if q>0 else 3*x<=2*b
        common = ~extreme(y,pairs[0][0])&~extreme(y,pairs[1][0])
        dx = 100*q*np.log(x/y)
        disagree = []
        for method,(b,c),db in zip(("A","M"),pairs,changes):
            key = side+method
            risk = ~extreme(y,b)
            fixed = risk&extreme(x,b)
            new = risk&extreme(x,c)
            trigger = new&~fixed
            block = fixed&~new
            same = fixed&new
            alone = risk&extreme(y,c)
            reverse = new&(dx<=0)
            near = abs(dx)<=5
            assert not (reverse&~trigger).any()
            assert not (block&(dx<=0)).any()
            print("counts",key,int(risk.sum()),int(new.sum()),int(fixed.sum()),int(same.sum()),
                  int(trigger.sum()),int(block.sum()),int(reverse.sum()),int((new&alone).sum()))
            record(key+"rate",risk,100.*new,100.*fixed)
            record(key+"new",new,100.*trigger)
            record(key+"lost",fixed,100.*block)
            record(key+"reverse",new,100.*reverse)
            record(key+"alone",new,100.*alone)
            record(key+"flat",new&near,100.*trigger)
            record(key+"addmove",trigger,dx,-q*db)
            record(key+"lossmove",block,dx,-q*db)
            record(key+"sidemove",new,dx,-q*db)
            disagree.append(100.*(trigger|block))
        for name,m in states:
            m = m&common
            if m.any():
                record(side+name+"diff",m,*disagree)
    book.show(annual=tuple(book.records),detail=tuple(k for k in book.records if
            k.endswith(("abs","diff","new","lost","reverse","rate"))))


def run(d):
    panel(d)
    investigate(d,d.daily["amount"])


if __name__=="__main__":
    run(load())
