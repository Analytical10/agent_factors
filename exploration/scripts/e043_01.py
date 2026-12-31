"""E043。个股同日同幅涨跌时，逆同行与顺同行的差别发生在哪段。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .event_paths import paths,logbp,segments,report,fmt,delete
from .missing_legs import loss
from .e021_01 import sector_move


def shape(mask):
    return [mask.sum().item(),int(mask.any(axis=0).sum()),int(mask.any(axis=1).sum())]


def peer_mean(z,ref,ind):
    # 行业和识别成员由 T 固定，观察腿仅用实际可见的原成员。
    out = np.full_like(z,np.nan)
    counts = np.zeros(z.shape,np.int32)
    total = np.zeros_like(counts)
    for k in range(len(z)):
        code,levels = pd.factorize(ind[k])
        take = code>=0
        pool = take&ref[k]
        valid = pool&np.isfinite(z[k])
        n = np.bincount(code[pool],minlength=len(levels))
        a = np.bincount(code[valid],minlength=len(levels))
        b = np.bincount(code[valid],weights=z[k,valid],minlength=len(levels))
        j = code[take]
        total[k,take] = n[j]
        counts[k,take] = a[j]
        out[k,take] = np.where((a[j]>=5)&(a[j]>=.8*n[j]),b[j]/np.maximum(a[j],1),np.nan)
    return out,counts,total


def setup(d,parity=0):
    h = d.daily
    t,s = d.eligible.axes
    ind = h["industry"].to_numpy()
    ref = np.array([int(code[5])%2==parity for code in s])
    r = logbp(h["close"],h["preclose"]).where(d.eligible.shift(fill_value=False)).to_numpy()
    x,jump,breadth = sector_move(r,ind,ref)
    outside = r-x
    mean = outside+jump
    group = ref[None,:]&np.isfinite(r)&pd.notna(ind)
    good = (~ref[None,:])&np.isfinite(x)
    active = good&(abs(r)>=100)&(abs(r)<=300)
    shock = (abs(jump)>=60)&(breadth>=2/3)&(mean*np.sign(jump)>=30)
    against = active&shock&(r*jump<0)
    along = active&shock&(r*jump>0)
    print("ref,test,ref days",ref.sum(),(~ref).sum(),shape(group))
    print("available,active,shock test,against,along",shape(good),shape(active),shape(active&shock),
          shape(against),shape(along))
    def logs(z):
        return np.log(z.astype(float).where(z>0)).to_numpy()
    width = logbp(h["high"],h["low"])
    prior = logbp(h["close"].shift(),h["close"].shift(6)).to_numpy()
    amount = h["amount"].astype(float)
    a = amount.shift().rolling(20).median()
    feats = {"chg":r,"size":logs(h["float_mv"].shift()),"hist":logs(width.shift().rolling(20).mean()),
             "money":logs(amount/a.where(a>0))}
    extras = {"gapT":logbp(h["open"],h["preclose"]).to_numpy(),
              "dayT":logbp(h["close"],h["open"]).to_numpy(),
              "recent":prior,"amp":width.to_numpy(),"price":logs(h["raw_close"].shift()),
              "cash":logs(a),"sector":mean,"jump":jump,"broad":breadth*100,"outside":outside}
    ready = np.isfinite(sum(feats.values()))
    against &= ready
    along &= ready
    print("ready",shape(against),shape(along))
    fields = list(zip(feats.values(),(60.,1.1,.35,.60)))
    return against,along,fields,np.sign(r),group,ind,{**feats,**extras}


def describe(d,idx,q,group,ind,h):
    i,u,v = idx
    sign = q[i,u]
    assert (sign==q[i,v]).all() and (ind[i,u]!=ind[i,v]).all()
    assert not (group[i,u]|group[i,v]).any()
    assert (h["sector"][i,u]*sign<=-30).all() and (h["sector"][i,v]*sign>=30).all()
    assert all((np.diff(np.sort(z.k.to_numpy()))>=2).all()
               for _,z in pd.DataFrame({"k":np.r_[i,i],"s":np.r_[u,v]}).groupby("s"))
    print("pairs",len(i),"stocks/date",len(np.unique(u)),len(np.unique(v)),len(np.unique(i)))
    for t,j in (("event",u),("control",v)):
        label = ind[i,j]
        print("industries,sector dates,top count",t,len(pd.unique(label)),len(set(zip(i,label))),
              pd.Series(label).value_counts().max())
    bal = [(a,z) for a,z in h.items() if a in ("size","price","hist","amp","money","cash","broad")]
    balance(i,u,v,bal)
    groups = (("up",sign>0),("down",sign<0))
    for key in ("chg","gapT","dayT","recent","sector","jump","outside"):
        z = h[key]
        report(d,i,u,v,sign*z[i,u],sign*z[i,v],key,detail=False,annual=key in ("recent","gapT","chg"))
    print("abs signed match,abs sector shock sizes",fmt(abs(h["chg"][i,u]-h["chg"][i,v]).mean(),
            abs(h["jump"][i,u]).mean(),abs(h["jump"][i,v]).mean()))
    g,p = segments(d)
    common = paths(d,i,u,v,sign,parts=(g,p),groups=groups)
    for name,z in (("gap",g),("post",p)):
        loss(d,i,u,v,sign,z,name)
    print("actual common",common.sum())
    for key,z in (("lag",h["recent"]),("gap",g),("post",p)):
        peer,seen,total = peer_mean(z,group,ind)
        assert (total[i,u]>=6).all() and (total[i,v]>=6).all()
        if key=="post":
            for name,j in (("event",u),("control",v)):
                ok = i+1<len(z)
                print("peer observations",name,ok.sum(),total[i[ok],j[ok]].sum(),seen[i[ok],j[ok]].sum(),
                      np.isfinite(peer[i[ok],j[ok]]).sum())
        x,y = sign*z[i,u],sign*z[i,v]
        a,b = sign*peer[i,u],sign*peer[i,v]
        joint = np.isfinite(x+y+a+b)
        print("on same pairs",key,joint.sum())
        report(d,i,u,v,x-a,y-b,"net "+key)
        for lbl,f,t0 in (("raw",x,y),("peers",a,b)):
            report(d,i[joint],u[joint],v[joint],f[joint],t0[joint],lbl+" "+key,
                   annual=True,detail=key=="post")
        if key in ("gap","post"):
            for label,mask in groups:
                report(d,i[mask],u[mask],v[mask],(x-a)[mask],(y-b)[mask],"net "+key+" "+label,
                       detail=key=="post",annual=key=="post")
        if key=="post" and joint.any():
            for lbl,w in (("raw",x-y),("net",(x-a)-(y-b))):
                for side,c in (("event",u),("ctrl",v)):
                    print("omit industry",lbl,side,fmt(*delete(w[joint],ind[i[joint],c[joint]])))
            for lbl,w in (("raw",x-y),("net",(x-a)-(y-b))):
                days = pd.DataFrame({"date":i[joint],"ind":ind[i[joint],u[joint]],"z":w[joint]})
                by = days.groupby(["date","ind"]).z.mean()
                print("event sector day",lbl,len(by),fmt(by.mean(),(by>0).mean()*100))


def run(d):
    panel(d)
    a,b,fs,q,group,ind,h = setup(d)
    idx = match(a,b,fs,1,equal=q)
    if len(idx[0]):
        describe(d,idx,q,group,ind,h)
    else:
        print("no matches")


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
