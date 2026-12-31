"""E036 深入 4. 固定实际成员核查行业调整变号的来源。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel,shape
from .e036_01 import setup
from .daily_pairs import match
from .event_paths import segments,fmt,delete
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
    assert idx.shape==(3,840)
    return (real,q),(idx,direction),offset


def outside(z,sector,involved):
    out = np.full_like(z,np.nan)
    for t in np.flatnonzero(involved.any(axis=1)):
        codes,levels = pd.factorize(sector[t])
        valid = (codes>=0)&np.isfinite(z[t])
        group = valid & ~involved[t]
        n = np.bincount(codes[group],minlength=len(levels))
        total = np.bincount(codes[group],weights=z[t,group],minlength=len(levels))
        target = valid&involved[t]
        j = codes[target]
        out[t,target] = np.where(n[j]>=5,z[t,target]-total[j]/np.maximum(n[j],1),np.nan)
    return out


def frame(d,idx,q,signals):
    i,u,v = idx
    s = q.to_numpy()[i,u]
    assert np.array_equal(s,q.to_numpy()[i,v])
    t = d.eligible.index[i]
    f = pd.DataFrame({"date":t,"s":s,"u":u,"v":v})
    for name,z in signals.items():
        for leg,col in (("a",u),("b",v)):
            f[name+leg] = s*z[i,col]
        f[name] = f[name+"a"]-f[name+"b"]
    return f.set_index(["date","s"])


def inspect(label,x):
    t = pd.DatetimeIndex(x.index.get_level_values(0))
    s = x.index.get_level_values(1)
    assert np.isfinite(x.to_numpy()).all()
    a,b = x["real"].to_numpy(),x["shift"].to_numpy()
    z = a-b
    def emit(k,m):
        if m.any():
            print("cell",label,k,m.sum(),t[m].nunique(),fmt(a[m].mean(),b[m].mean(),
                  z[m].mean(),np.median(z[m]),100*np.mean(z[m]<0)))
    emit("all",s!=0)
    emit("up",s>0)
    emit("down",s<0)
    for year in sorted(set(t.year)):
        emit(year,t.year==year)
    print("jack",label,fmt(*delete(z,t.values),*delete(z,t.to_period("M").asi8)))


def sample(data,idx,mask,keys,label):
    coll = {}
    for leg,f in data.items():
        valid = f.index.isin(idx)
        m = valid & f[mask].notna().all(axis=1).to_numpy()
        sub = f.loc[m]
        print("pairs",label,leg,"eligible kept stocks days",int(valid.sum()),len(sub),
              sub.u.nunique(),sub.v.nunique(),sub.index.get_level_values(0).nunique())
        for k in mask:
            print("legs",label,leg,k,*(int(f.loc[valid,k+c].count()) for c in ("a","b","")))
        coll[leg] = sub.groupby(level=[0,1])[keys].mean()
    shared = coll["real"].index.intersection(coll["shift"].index)
    print("cells",label,len(idx),len(coll["real"]),len(coll["shift"]),len(shared))
    both = {}
    for leg,f in data.items():
        valid = f.index.isin(shared)&f[mask].notna().all(axis=1).to_numpy()
        sub = f.loc[valid]
        print("frozen",label,leg,len(sub),sub.u.nunique(),sub.v.nunique(),
              sub.index.get_level_values(0).nunique())
    for k in keys:
        x = pd.DataFrame({leg:w.loc[shared,k] for leg,w in coll.items()})
        inspect(label+"_"+k,x)
        both[k] = x
    for k in ("g","p"):
        if "industry"+k in both:
            assert np.allclose(both["raw"+k]-both["industry"+k],both["old"+k])
        if "external"+k in both:
            assert np.allclose(both["raw"+k]-both["external"+k],both["away"+k])
    return both


def run(d):
    panel(d)
    real,fake,_ = comparisons(d)
    involved = np.zeros(d.eligible.shape,bool)
    for (i,u,v),q in (real,fake):
        involved[i,u] = True
        involved[i,v] = True
    assert involved.sum()==2*(393+840)
    sectors = d.daily["industry"].to_numpy()
    signals = {}
    for k,z in zip(("g","p"),segments(d)):
        signals["raw"+k] = z
        signals["old"+k] = residual(z,sectors)
        signals["away"+k] = outside(z,sectors,involved)
        signals["industry"+k] = z-signals["old"+k]
        signals["external"+k] = z-signals["away"+k]
    data = {"real":frame(d,*real,signals),"shift":frame(d,*fake,signals)}
    idx = data["real"].index.unique().intersection(data["shift"].index.unique())
    assert len(idx)==138
    for f in data.values():
        for k in ("raw","old","away"):
            assert f[k+"g"].notna().equals(f[k+"p"].notna())
    old = sample(data,idx,["oldg","oldp"],["rawg","rawp","industryg","industryp","oldg","oldp"],"orig")
    allkeys = [nm+k for nm in ("raw","industry","old","external","away") for k in ("g","p")]
    out = sample(data,idx,["oldg","oldp","awayg","awayp"],allkeys,"clean")
    for leg in ("real","shift"):
        for k in ("g","p"):
            print("decomp",leg,k,fmt(old["raw"+k][leg].mean(),old["industry"+k][leg].mean(),
                old["old"+k][leg].mean(),out["raw"+k][leg].mean(),out["external"+k][leg].mean(),
                out["away"+k][leg].mean()))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
