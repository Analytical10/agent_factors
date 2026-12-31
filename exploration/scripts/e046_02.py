"""E046 深入 1。直接同行、当日路径及两者同时约束，区分重配与换样。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e046_01 import setup
from .paired import panel
from .event_paths import report,segments,fmt
from .daily_pairs import match
from .missing_legs import loss


def models(d):
    a,b,q,fs,f = setup(d)
    ind = d.daily["industry"].to_numpy()
    width = f["amp"]
    ln = np.log(np.where(width>0,width,np.nan))
    tight = fs[:2]+[(f["dayT"],50),fs[-1],(ln,.20)]
    plans = {"old":(fs,False),"sector":(fs,True),"path":(tight,False),"both":(tight,True)}
    results = {}
    for name,(filters,local) in plans.items():
        use = filters+[(q,.5)] if local else filters
        i,u,v = match(a,b,use,1,equal=ind if local else q)
        assert np.array_equal(q[i,u],q[i,v])
        if local:
            assert (ind[i,u]==ind[i,v]).all()
        print("model",name,len(i),np.sum(ind[i,u]==ind[i,v]),"tail",(i+1==len(q)).sum())
        results[name] = (i,u,v)
    assert len(results["old"][0])==6813
    return q,f,results


def summary(d,name,idx,q,f,segments0):
    i,u,v = idx
    if not len(i):
        return
    sign = q[i,u]
    for label in ("gapT","clear","dayT","hist","size","amp","relative","price","past","prior","dist","total"):
        z = f[label]
        report(d,i,u,v,z[i,u],z[i,v],name+" "+label,annual=False,detail=False)
    print("abs match",name,fmt(*(np.mean(abs(f[k][i,u]-f[k][i,v]))
                               for k in ("gapT","clear","dayT","hist","amp"))))
    masks = []
    for label,z in segments0:
        x,y = sign*z[i,u],sign*z[i,v]
        mask = report(d,i,u,v,x,y,name+" "+label)
        masks.append(mask)
        loss(d,i,u,v,sign,z,name+"_"+label)
        for side,keep in (("up",sign>0),("down",sign<0)):
            if keep.any():
                report(d,i[keep],u[keep],v[keep],x[keep],y[keep],name+" "+label+" "+side,
                       annual=label=="post",detail=False)
    print("common",name,(masks[0]&masks[1]).sum(),np.sum(masks[0]!=masks[1]))
    if np.any(masks[0]!=masks[1]):
        k = masks[0]&masks[1]
        for label,z in segments0:
            report(d,i[k],u[k],v[k],(sign*z[i,u])[k],(sign*z[i,v])[k],name+" common "+label)


def same_event(d,name,old,new,q,segments0):
    def to_frame(idx,tag):
        return pd.DataFrame(dict(zip(("i","u",tag),idx)))
    pairs = to_frame(old,"v").merge(to_frame(new,"w"),on=["i","u"],how="outer",
                                    validate="one_to_one",indicator=True)
    joint = pairs[pairs._merge=="both"]
    print("join old only,new only,common,same ctrl",name,(pairs._merge=="left_only").sum(),
          (pairs._merge=="right_only").sum(),len(joint),(joint.v==joint.w).sum())
    if not len(joint):
        return
    i,u,v,w = (joint[a].to_numpy(int) for a in ("i","u","v","w"))
    e = q[i,u]
    for label,z in segments0:
        x,y,t = [e*z[i,j] for j in (u,v,w)]
        ok = np.isfinite(x+y+t)
        print("triple",name,label,len(i),ok.sum(),(ok&(v!=w)).sum())
        if not ok.any():
            continue
        assert np.allclose((x-t)[ok]-(x-y)[ok],(y-t)[ok],atol=1e-7)
        for tag,a,b,aa,bb in (("old",u,v,x,y),("new",u,w,x,t),("change",v,w,y,t)):
            report(d,i[ok],a[ok],b[ok],aa[ok],bb[ok],name+" "+tag+" "+label,
                   annual=label=="post",detail=(label=="post" and tag=="change"))
        use = ok&(v!=w)
        if use.any():
            report(d,i[use],v[use],w[use],y[use],t[use],name+" changed "+label,
                   detail=False,annual=False)


def run(d):
    panel(d)
    q,f,groups = models(d)
    g,p = segments(d)
    i,u,v = groups["old"]
    assert abs(np.nanmean(q[i,u]*(p[i,u]-p[i,v]))-4.258)<.001
    obs = [("gap",g),("post",p)]
    for tag in ("sector","path","both"):
        summary(d,tag,groups[tag],q,f,obs)
        same_event(d,tag,groups["old"],groups[tag],q,obs)
    if len(groups["both"][0]):
        same_event(d,"within",groups["sector"],groups["both"],q,obs)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
