"""E059 深入 2。保留原三元组，分解日期消失及当日样本更换，重算可用历史。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import segments,report,fmt
from .e059_01 import data,triads
from .e059_02 import stable_codes,aggregate,calendar,exposure


def flexible(sec,idx,field,z):
    i,a,u,v = idx
    past = i[:,None]+np.arange(-60,0)
    def reference(field,dates,j,members=None):
        tag = sec[dates,j[:,None]]
        sums,cnt = aggregate(field,sec)
        sx = sums[dates,tag]
        n = cnt[dates,tag]
        m = cnt.sum(axis=1)[dates]-n
        mv = sums.sum(axis=1)[dates]-sx
        for k in (a,u,v):
            value = field[dates,k[:,None]]
            code = sec[dates,k[:,None]]
            take = np.isfinite(value)&(code>=0)
            same = take&(code==tag)
            other = take&(code!=tag)
            n,m = n-same,m-other
            sx = sx-np.where(same,value,0.)
            mv = mv-np.where(other,value,0.)
        ok = (n>=5)&(m>=150)&(tag>=0)
        if members is not None:
            sn = members[dates,tag]
            ok &= (n>=.8*(sn-3))&(m>=.8*(members.sum(axis=1)[dates]-sn))
        outside = np.where(ok,mv/np.maximum(m,1),np.nan)
        return outside,sx/np.maximum(n,1)-outside,n,m
    _,members = aggregate(np.ones_like(field),sec)
    market,industry,_,_ = reference(z,i[:,None],u,members)
    present = np.isfinite(market.ravel()+industry.ravel())
    comp,counts = [],[]
    for j in (u,v):
        x,y,n,m = reference(field,past,j)
        target = field[past,j[:,None]]
        keep = np.isfinite(x+y+target)
        size = keep.sum(axis=1)
        counts.append((size,n,m))
        def dev(t):
            v0 = np.where(keep,t,0.)
            mu = v0.sum(axis=1)/np.maximum(size,1)
            return np.where(keep,v0-mu[:,None],0.)
        def dot(s,t):
            return (s*t).sum(axis=1)
        h,r,t = dev(x),dev(y),dev(target)
        aa,bb,ab = dot(h,h),dot(r,r),dot(h,r)
        det = aa*bb-ab*ab
        fit = (size>=45)&(det>1e-10*aa*bb)&(det>0)
        det = np.where(fit,det,np.nan)
        p,q = dot(h,t),dot(r,t)
        beta,gamma = (bb*p-ab*q)/det,(aa*q-ab*p)/det
        comp.append(beta*market.ravel()+gamma*industry.ravel())
    size,n,m = counts[0]
    return np.stack(comp,axis=1),present,np.minimum(size,counts[1][0]),np.minimum(n,counts[1][1]),np.minimum(m,counts[1][2])


def run(d):
    panel(d)
    f = data(d)
    idx,_,_ = triads(d,f)
    i,a,u,v = idx
    q = np.sign(f["net"][i,a]-f["net"][i,u])
    sec = stable_codes(d)
    g,p = segments(d)
    seen = np.isfinite(g[i,u]+p[i,u]+g[i,v]+p[i,v])
    assert len(i)==17128 and seen.sum()==16935
    few = np.bincount(i)[i]<10
    for name,z,field in (("g",g,f["Tgap"]),("p",p,f["Tday"])):
        (stable,ok,ref),(_,_,_,mkt,ind) = exposure(sec,idx,field,z)
        main = seen&ok&ref
        other = seen&~main
        live = np.isin(i,i[main])
        full = seen&~live
        assert main.sum()==16448 and len(np.unique(i[full]))==49
        new,present,n,inside,outside = flexible(sec,idx,field,z)
        ready = np.isfinite(new.sum(axis=1))
        assert np.array_equal(ref,present)
        assert (ready[main]).all() and np.allclose(new[main],(mkt+ind)[main],atol=1e-7)
        joint = seen&ready
        recover = other&ready
        raw = np.stack([z[i,u],z[i,v]],axis=1)
        net = raw-new
        def size(mask):
            return [int(mask.sum()),len(np.unique(i[mask]))]
        def show(label,mask,mat=raw,detail=True):
            if not mask.any():
                return
            x,y = (mat[mask]*q[mask,None]).T
            report(d,i[mask],u[mask],v[mask],x,y,name+label,annual=detail,detail=detail)
            if detail:
                calendar(d,i[mask],x,y,name+label)
        counts = [other&~stable,other&stable&~ok,other&ok&~ref]
        assert np.array_equal(sum(v0.astype(int) for v0 in counts),other.astype(int))
        for cause,mask in zip(("labels","history","reference"),counts):
            print("cause",name,cause,*size(mask),*size(mask&full),*size(mask&recover))
            show(cause,mask,detail=True)
        print("retained",name,*size(main),*size(joint),*size(recover),*size(full&ready),*size(seen&~ready))
        for sel,k in ((other,"loss"),(full,"lostdate"),(other&live,"within"),(recover,"restored")):
            if sel.any():
                print("history",name,k,*size(sel),*size(sel&few),n[sel].min(),fmt(n[sel].mean()),n[sel].max())
        mask = other&stable&~ok
        print("bind",name,*size(mask&(inside<5).any(axis=1)),*size(mask&(outside<150).any(axis=1)))
        if name=="p":
            past = i[:,None]+np.arange(-60,0)
            for label,miss in (("inside",inside<5),("outside",outside<150)):
                values,cnt = np.unique(past[mask[:,None]&miss],return_counts=True)
                if len(values):
                    m = cnt.argmax()
                    print("source",label,len(values),str(d.eligible.index[values[m]].date()),cnt[m])
            for yr in range(2019,2024):
                ids = np.unique(i[full&(d.eligible.index[i].year==yr)])
                if len(ids):
                    print("lost dates",yr,len(ids),str(d.eligible.index[ids.min()].date()),
                          str(d.eligible.index[ids.max()].date()))
        for label,mask in (("allSeen",seen),("keptDate",seen&live),("kept",main),("lostDate",full),
                           ("lostPair",other&live),("newRaw",joint),("recoverRaw",recover),("rest",seen&~ready)):
            show(label,mask)
        for label,mask in (("newNet",joint),("recoverNet",recover),("fewNet",few&joint),("manyNet",~few&joint),
                           ("upNet",(q>0)&joint),("downNet",(q<0)&joint)):
            show(label,mask,net)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
