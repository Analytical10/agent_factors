"""E061 深入 2。固定同一个午后股，换上午参照，额外核对前两日早盘。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import report
from .e061_01 import setup,pair
from .e061_02 import halfhour


def shared(d,dates):
    f = setup(d,dates)
    pre = halfhour(d,[k-1 for k in dates])
    f["baseR"] = np.full(d.eligible.shape,np.nan)
    f["baseN"] = np.full(d.eligible.shape,np.nan)
    f["baseR"][1:] = pre["range"][:-1]
    z = pre["trades"][:-1]
    f["baseN"][1:] = np.log(np.where(z>0,z,np.nan))
    orig = pair(d,f)
    idx = pair(d,f,extra=(("prior",100),("baseR",50),("baseN",.70)))
    assert len(orig[0])==3902 and len(idx[0])==1772
    a,b = [{(i,u):v for i,u,v in zip(*r)} for r in (orig,idx)]
    i,u,v,w = np.asarray([(k,j,a[k,j],b[k,j]) for k,j in b if (k,j) in a],int).T
    assert len(i)==1667 and (v==w).sum()==767
    for name,cond in (("all",u>=0),("new",v!=w),("fixed",v==w)):
        print("shared",name,cond.sum(),*[len(np.unique(h[cond])) for h in (u,v,w,i)])
    return (i,u,v,w),pre


def run(d):
    panel(d)
    dates = list(range(4,len(d.eligible)-1,6))
    (i,u,v,w),pre = shared(d,dates)
    focus = np.unique(i)
    old = halfhour(d,[k-2 for k in focus])
    nxt = halfhour(d,[k+1 for k in focus])
    for fld,key in (("range","R"),("body","B"),("width","W"),("trades","N")):
        def read(mat,offset):
            return np.stack([mat[fld][i+offset,j] for j in (u,v,w)],axis=1)
        h,p,y = read(old,-2),read(pre,-1),read(nxt,1)
        valid = np.isfinite(h+p+y).all(axis=1)
        print("coverage",key,*[np.isfinite(t).all(axis=1).sum() for t in (h,p,y)],valid.sum(),
              (valid&(v==w)).sum(),(valid&(v!=w)).sum())
        for g,mask in (("",valid),("c",valid&(v!=w)),("s",valid&(v==w))):
            if g=="s" and key!="R":
                continue
            print("stocks",key+g,*[len(np.unique(z[mask])) for z in (u,v,w,i)])
            for name,mat in (("old",h),("start",p),("after",y),("recent",y-p),("long",y-h),("prior",p-h)):
                if name=="prior" and key!="R":
                    continue
                if g=="s" and name not in ("recent","long"):
                    continue
                a,b,c = mat[mask].T
                assert np.allclose((a-c)-(a-b),b-c)
                for r,x,j,z in (("a",a,v,b),("b",a,w,c),("d",b,w,c)):
                    if g=="s" and r!="b":
                        continue
                    if g=="c" and key!="R" and r!="d":
                        continue
                    label = key+g+name+r
                    detail = key=="R" or (r=="d" and name in ("recent","long"))
                    annual = key=="R" or r=="d"
                    report(d,i[mask],u[mask],j[mask],x,z,label,annual=annual,detail=detail)
        for tag,ok in (("all",np.ones(len(i),bool)),("changed",v!=w)):
            v0 = np.isfinite(y).all(axis=1)
            use = np.isfinite(p).all(axis=1)&np.isfinite(h).all(axis=1)
            print("losses",key,tag,int((ok&~use).sum()),int((ok&~v0).sum()),
                  *[int((ok&~np.isfinite(y[:,j])).sum()) for j in range(3)])


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
