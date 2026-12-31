"""E036 深入 3. 真均价与偏移线的放量差，同日同来向核对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .e036_01 import setup,describe
from .daily_pairs import match
from .event_paths import segments,report,fmt,delete
from .e020_02 import residual


def comparisons(d):
    a,b,fs,q,attrs,aux = setup(d)
    stock = dict(attrs)
    meta = dict(aux)
    R = meta["old R"]
    old = [(stock["old net"],150),(np.log(R.where(R>0)),.40)]
    real = match(a,b,fs+old,5)
    assert real.shape==(3,393)
    delta = stock["T minus W"]
    offset = 200*np.sign(delta)
    here = delta-offset
    before = stock["C1 minus W"]-offset
    prior = stock["C2 minus W"]-offset
    direction = -np.sign(before)
    net = stock["T net"]
    money = meta["old multiple"]
    usable = ((before.abs()>=100)&(prior*direction<0)&(here.abs()<=75)
              &(delta.abs()>=125)&(direction*net>=50)&(direction*net<=400)
              &np.isfinite(money+meta["T L"]+meta["ln A"])&(meta["T R"]>0))
    event = usable&(money>=2)
    ctrl = usable&(money>=.80)&(money<=1.25)
    assert not ((a|b)&(event|ctrl)).to_numpy().any()
    print("placebo usable,events,controls",shape(usable),shape(event),shape(ctrl))
    for label,mask in (("higher",offset>0),("lower",offset<0)):
        print("shift",label,shape(event&mask),shape(ctrl&mask))
    idx = match(event,ctrl,[fs[0],(here,55)]+fs[2:]+old,5,equal=offset)
    print("selection real,shifted",len(real[0]),len(idx[0]))
    attrs2 = [("C2 vs line",prior),("C1 vs line",before),("T vs line",here)]+attrs
    describe(d,idx,direction,attrs2,aux)
    return (real,q),(idx,direction),offset


def daily_group(d,idx,q,g,p,sg,sp):
    i,u,v = idx
    s = q.to_numpy()[i,u]
    assert np.array_equal(s,q.to_numpy()[i,v])
    x = pd.DataFrame({"date":d.eligible.index[i],"sign":s,"count":np.ones(len(i))})
    for name,z in (("gap",g),("post",p),("net gap",sg),("net post",sp)):
        x[name] = s*(z[i,u]-z[i,v])
    return x.groupby(["date","sign"]).mean()


def joint(real,fake):
    both = real.index.intersection(fake.index)
    print("date sign groups original,shift,both",len(real),len(fake),len(both))
    for key in ("gap","post","net gap","net post"):
        a,b = real.loc[both,key],fake.loc[both,key]
        ok = np.isfinite(a)&np.isfinite(b)
        print("coverage",key,len(both),a.count(),b.count(),ok.sum())
        if not ok.any():
            continue
        r,c = a[ok],b[ok]
        t = r.index.get_level_values(0)
        s = r.index.get_level_values(1)
        z = (r-c).to_numpy()
        def show(label,k):
            if k.any():
                print("contrast",key,label,int(k.sum()),t[k].nunique(),
                      fmt(r[k].mean(),c[k].mean(),z[k].mean(),np.median(z[k]),100*np.mean(z[k]<0)))
        show("total",np.ones(len(z),bool))
        show("up",s>0)
        show("down",s<0)
        for year in sorted(set(t.year)):
            show(str(year),t.year==year)
        print("sensitivity",key,fmt(*delete(z,t.values),*delete(z,t.to_period("M").asi8)))


def run(d):
    panel(d)
    (real,q),(fake,direction),offset = comparisons(d)
    if not len(fake[0]):
        return
    g,p = segments(d)
    i,u,v = fake
    s = direction.to_numpy()[i,u]
    above = offset.to_numpy()[i,u]>0
    assert np.array_equal(above,offset.to_numpy()[i,v]>0)
    for label,k in (("higher",above),("lower",~above)):
        for key,z in (("gap",g),("post",p)):
            x,y = (s[k]*z[i[k],j[k]] for j in (u,v))
            report(d,i[k],u[k],v[k],x,y,label+" "+key,annual=key=="post",detail=key=="post")
    sec = d.daily["industry"].to_numpy()
    sg,sp = residual(g,sec),residual(p,sec)
    joint(daily_group(d,real,q,g,p,sg,sp),daily_group(d,fake,direction,g,p,sg,sp))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
