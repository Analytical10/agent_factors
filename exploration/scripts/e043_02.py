"""E043 深入 1。互换识别和观察股票，用此前同一时段的实际同行响应核对。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .event_paths import report,paths,segments,logbp,fmt
from .missing_legs import loss
from .daily_pairs import match,balance
from .e021_01 import sector_move
from .e043_01 import setup,peer_mean,shape


def history(d,parity,key):
    h = d.daily
    ref = np.array([int(code[5])%2==parity for code in d.eligible.columns])
    ind = h["industry"].to_numpy()
    y = (logbp(h["open"],h["close"].shift()) if key=="gap"
         else logbp(h["close"],h["open"]).where(d.eligible.shift(fill_value=False)))
    excess,move,_ = sector_move(y,ind,ref)
    joint = np.isfinite(excess+move)
    x = pd.DataFrame(np.where(joint,move,np.nan)).shift()
    y = pd.DataFrame(np.where(joint,excess,np.nan)).shift()
    def lag(z):
        return z.rolling(60,min_periods=60).mean()
    mx,my = lag(x),lag(y)
    var = lag(x*x)-mx*mx
    beta = (lag(x*y)-mx*my)/var.where(var>0)
    # 只返回事件日前估计，保留原始斜率。
    return beta.to_numpy(),(my-beta*mx).to_numpy()


def market(z,group,ind):
    x = np.full_like(z,np.nan)
    for k,row in enumerate(z):
        c,labs = pd.factorize(ind[k])
        take = c>=0
        pool = group[k]&take
        obs = pool&np.isfinite(row)
        cnt = pool.sum()-np.bincount(c[pool],minlength=len(labs))
        n = obs.sum()-np.bincount(c[obs],minlength=len(labs))
        a = row[obs].sum()-np.bincount(c[obs],weights=row[obs],minlength=len(labs))
        j = c[take]
        x[k,take] = np.where((n[j]>=150)&(n[j]>=.80*cnt[j]),a[j]/np.maximum(n[j],1),np.nan)
    return x


def check(d,parity,key,z,idx,sign,group,ind):
    i,u,v = idx
    beta,alpha = history(d,parity,key)
    peer,_,_ = peer_mean(z,group,ind)
    other = market(z,group,ind)
    comp = other+beta*(peer-other)
    valid = np.isfinite(beta[i,u]+beta[i,v])
    obs = np.isfinite(z[i,u]+z[i,v])
    joint = valid&obs&np.isfinite(comp[i,u]+comp[i,v])
    assert (joint<=valid).all() and np.isfinite(comp[i,u]+comp[i,v]+z[i,u]+z[i,v]).sum()==joint.sum()
    prefix = "s"+str(parity)+" "+key+" "
    def compare(name,field,which=None,orient=True,wide=False,detail=False):
        if which is None:
            which = joint
        if not which.any():
            return
        w = sign[which] if orient else 1.
        x,y = (w*field[i[which],j[which]] for j in (u,v))
        report(d,i[which],u[which],v[which],x,y,prefix+name,annual=wide,detail=detail)
    print("match/stock seen/beta/stock beta/joint",prefix,len(i),obs.sum(),valid.sum(),(valid&obs).sum(),joint.sum())
    compare("beta",beta,np.ones(len(i),bool),False)
    compare("allNet",z-comp,np.ones(len(i),bool),True,True,True)
    compare("betaVisible",beta,orient=False)
    compare("priorMean",alpha)
    compare("outside",other)
    compare("peer",peer)
    compare("scaled",comp)
    compare("raw",z,wide=True,detail=True)
    compare("unit",z-peer,wide=True,detail=True)
    compare("adjust",peer-comp,wide=True,detail=True)
    compare("demean",z-comp-alpha,wide=True,detail=True)
    for label,flag in (("up",sign>0),("down",sign<0),
                       ("lower",beta[i,u]<beta[i,v]),("higher",beta[i,u]>=beta[i,v])):
        keep = flag&joint
        compare(label+"Beta",beta,keep,False)
        compare(label+"Raw",z,keep)
        compare(label+"Unit",z-peer,keep)
        compare(label+"Net",z-comp,keep,wide=key=="post")
    return joint, sign*(z-comp)[i,u], sign*(z-comp)[i,v]


def run(d):
    panel(d)
    g,p = segments(d)
    for parity in (0,1):
        a,b,fs,q,group,ind,h = setup(d,parity)
        idx = match(a,b,fs,1,equal=q)
        i,u,v = idx
        if not len(i):
            continue
        sign = q[i,u]
        assert (sign==q[i,v]).all() and (ind[i,u]!=ind[i,v]).all()
        assert not (group[i,u]|group[i,v]).any()
        if parity==0:
            assert len(i)==5342 and abs(np.nanmean(sign*(p[i,u]-p[i,v]))+5.730)<.001
        else:
            balance(i,u,v,[(x,h[x]) for x in ("size","hist","money","price","amp","broad")])
            for key in ("recent","gapT","dayT","chg","sector","jump"):
                z = h[key]
                report(d,i,u,v,sign*z[i,u],sign*z[i,v],"swap "+key,annual=False,detail=False)
            paths(d,i,u,v,sign,parts=(g,p),groups=(("up",sign>0),("down",sign<0)))
            for name,z in (("gap",g),("post",p)):
                loss(d,i,u,v,sign,z,name)
        a1,x,y = check(d,parity,"gap",g,idx,sign,group,ind)
        a2,r,s = check(d,parity,"post",p,idx,sign,group,ind)
        print("both legs",parity,a1.sum(),a2.sum(),(a1&a2).sum(),(a1!=a2).sum(),flush=True)
        use = a1&a2
        if use.any() and not np.array_equal(a1,a2):
            for k,v1,v2 in (("gap",x,y),("post",r,s)):
                report(d,i[use],u[use],v[use],v1[use],v2[use],"common"+str(parity)+" "+k)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
