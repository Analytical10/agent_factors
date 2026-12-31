"""E059 深入 3。控制过去走势、价格、振幅与相对额，保留原先的双方向假设。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import segments,report,fmt
from .e059_01 import data,triads,analyze
from .e059_02 import stable_codes,calendar
from .e059_03 import flexible


def run(d):
    panel(d)
    f = data(d)
    original,_,_ = triads(d,f)
    i0,a0,u0,v0 = original
    assert len(i0)==17128
    extra = (("old",120),("past",200),("price",.60),("amp",120),("relative",.60))
    good = np.logical_and.reduce([abs(f[k][i0,u0]-f[k][i0,v0])<=w for k,w in extra])
    idx,h,l = triads(d,f,extra=extra)
    i,a,u,v = idx
    if not len(i):
        return
    for k,w in extra:
        print("extra",k,fmt(abs(f[k][i,u]-f[k][i,v]).mean()))
    analyze(d,f,idx,h,l)
    sec = stable_codes(d)
    g,p = segments(d)
    q = np.sign(f["net"][i,a]-f["net"][i,u])
    q0 = np.sign(f["net"][i0,a0]-f["net"][i0,u0])
    prev = set(zip(*original))
    same = np.array([tuple(row) in prev for row in zip(*idx)],dtype=bool)
    common = set(zip(i0,a0)).intersection(set(zip(i,a)))
    print("overlap",good.sum(),same.sum(),len(common))
    assert same.sum()<=good.sum()
    for name,z,field in (("g",g,f["Tgap"]),("p",p,f["Tday"])):
        comp,_,_,_,_ = flexible(sec,idx,field,z)
        raw = np.stack((z[i,u],z[i,v]),axis=1)
        net = raw-comp
        seen = np.isfinite(raw.sum(axis=1))
        joint = np.isfinite(net.sum(axis=1))
        print("coverage",name,seen.sum(),joint.sum(),(joint&same).sum(),(joint&~same).sum())
        def show(label,mask,mat):
            if mask.any():
                x,y = (mat[mask]*q[mask,None]).T
                report(d,i[mask],u[mask],v[mask],x,y,name+label)
                calendar(d,i[mask],x,y,name+label)
        for key,mask in (("all",joint),("up",joint&(q>0)),("down",joint&(q<0)),
                         ("same",joint&same),("added",joint&~same)):
            show(key+"Raw",mask,raw)
            show(key+"Net",mask,net)
        old = good&np.isfinite(z[i0,u0]+z[i0,v0])
        if old.any():
            x,y = [q0[old]*z[i0[old],j[old]] for j in (u0,v0)]
            report(d,i0[old],u0[old],v0[old],x,y,name+"priorOK")
            calendar(d,i0[old],x,y,name+"priorOK")
    for fld in ("net","past","old","Tday","Tgap"):
        z = f[fld]
        for tag,sel in (("Up",q>0),("Down",q<0)):
            x,y = [q[sel]*z[i[sel],j[sel]] for j in (u,v)]
            report(d,i[sel],u[sel],v[sel],x,y,"before"+tag+fld,annual=False,detail=False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
