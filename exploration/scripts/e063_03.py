"""E063 深入 2。锁定新低量配对，逐日拆出前五日与后段共同时钟和同业差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e036_05 import outside
from .e063_01 import setup
from .event_paths import segments,logbp,report


def recover(d):
    a,b,z,q,fs = setup(d)
    vol = d.daily["volume"].astype(float)
    ref = vol.shift(2).rolling(20).median()
    old = (vol.shift()/ref.where(ref>0)).to_numpy()
    today = (vol/ref.where(ref>0)).to_numpy()
    valid = np.isfinite(old+today)&(old>.75)&(z["oldVol"]>.75)&(today>0)
    kb = valid&(today>=.9)&(today<=1.1)
    ka = valid&(today<=.75)
    more = [(np.log(z["oldVol"]),.30),(np.log(z["recent"]),.25),(z["prior"],150)]
    i,u,v = match(a&ka,b&kb,fs+more,1,equal=q)
    assert len(i)==1867 and np.sum(q[i,u]>0)==481
    return (i,u,v),q[i,u]


def run(d):
    panel(d)
    (i,u,v),q = recover(d)
    h = d.daily
    sec = h["industry"].to_numpy()
    en = d.eligible.to_numpy()
    g,p = segments(d)
    oldGap = logbp(h["open"],h["close"].shift()).to_numpy()
    oldDay = logbp(h["close"],h["open"]).to_numpy()
    seq = {}
    for t in range(-5,2):
        day = i+min(t,0)
        mask = np.zeros(en.shape,bool)
        mask[day,u] = mask[day,v] = True
        assert mask.sum()==2*len(i) and day.min()>=1
        for key,x in zip(("gap","post"),(g,p) if t==1 else (oldGap,oldDay)):
            adj = outside(x,sec,mask)
            def two(z):
                return q[:,None]*np.stack([z[day,j] for j in (u,v)],axis=1)
            r,y = two(x),two(adj)
            seq[t,key] = np.stack((r,r-y,y),axis=2)
            for name,c in (("raw",r),("net",y)):
                valid = np.isfinite(c)
                both = valid.all(axis=1)
                print("cover",t,key,name,*valid.sum(axis=0),both.sum(),
                      *[len(np.unique(j[both])) for j in (u,v,i)])
                if t==1:
                    report(d,i,u,v,*c.T,"ref"+key+name,annual=False,detail=False)
    joint = np.isfinite(np.stack(list(seq.values()))).all(axis=(0,2,3))
    print("joint",len(i),joint.sum(),(joint&(q>0)).sum(),(joint&(q<0)).sum(),(i+1>=len(en)).sum())
    def show(key,z,sel,annual=True,detail=False):
        sel = sel&joint
        if sel.any():
            report(d,i[sel],u[sel],v[sel],*z[sel].T,key,annual=annual,detail=detail)
    groups = (("Both",joint),("Up",q>0),("Down",q<0))
    for key in ("gap","post"):
        pre = np.stack([seq[t,key] for t in range(-5,0)])
        avg = pre.mean(axis=0)
        now = seq[0,key]
        nxt = seq[1,key]
        for side,m in groups:
            for j in range(5):
                show(side+key+"day"+str(j+1),pre[j,:,:,2],m,False)
            for step,z in (("Pre",avg),("Now",now),("Next",nxt),("Delta",nxt-avg)):
                assert np.allclose(z[joint,:,0]-z[joint,:,1],z[joint,:,2])
                for j,nm in enumerate(("Raw","Peer","Net")):
                    show(side+key+step+nm,z[:,:,j],m,nm!="Peer",key=="post" and nm=="Net")
            if key=="post":
                before = avg[:,0,2]-avg[:,1,2]
                for name,k in (("Plus",before>0),("Other",before<=0)):
                    show(side+name+"Pre",avg[:,:,2],m&k,False)
                    show(side+name+"Next",nxt[:,:,2],m&k,True,True)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
