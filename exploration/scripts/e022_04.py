"""E022 深入 3. 相近尾六分钟同向净跳变，对照价变集中在前半和后半的股票。"""
import numpy as np
from exploration.data import load
from .paired import panel,shape
from .daily_pairs import match,balance
from .event_paths import paths,segments,report,fmt,logbp,delete
from .e022_01 import collect,candidates
from .e020_02 import residual


def timing(d,z):
    move,tick,prior,early,share = z
    total = move+early
    _,_,fs = candidates(d,z)
    px = d.daily["raw_close"].astype(float)
    ntick = np.rint(px.to_numpy()*100*(1-np.exp(-total/10000)))
    ready = ((px>=5)&(abs(total)>=30)&(abs(total)<80)&(abs(ntick)>=3))
    for f,_ in fs:
        ready &= np.isfinite(f)
    late = ready&(abs(early)<=.25*abs(total))
    ahead = ready&(abs(move)<=.25*abs(total))
    print("timing ready,late,ahead",shape(ready),shape(late),shape(ahead))
    fs2 = [(total,15),(fs[0][0],60),(fs[1][0],.70),(fs[2][0],.30),(fs[3][0],.50)]
    return late,ahead,fs2


def run(d):
    panel(d)
    t,s = d.eligible.axes
    z = collect(d,np.arange(20,len(t)))
    a,b,fs = timing(d,z)
    i,u,v = match(a,b,fs,1)
    if not len(i):
        print("no pairs")
        return
    move,tick,prior,early,share = z
    q = np.sign((move+early)[i,u])
    balance(i,u,v,[("price",fs[2][0]),("A",fs[3][0]),("amount",fs[4][0]),("share",100*share)])
    for name,w in [("net",move+early),("early",early),("late",move),("T",np.asarray(fs[1][0])),
                   ("prior27",prior-early),("pre5",logbp(d.daily["close"].shift(),d.daily["close"].shift(6)).to_numpy())]:
        x,y = [q*w[i,j] for j in (u,v)]
        print(name,fmt(x.mean(),y.mean(),(x-y).mean(),abs(x-y).mean()))
    g,p = segments(d)
    masks = [("up",q>0),("down",q<0)]
    paths(d,i,u,v,q,parts=(g,p),groups=masks)
    sec = d.daily["industry"].to_numpy()
    for label,f in [("gap",g),("post",p)]:
        z1 = residual(f,sec)
        report(d,i,u,v,q*z1[i,u],q*z1[i,v],"sector "+label,annual=label=="post")
    print("relative T sector",np.sum(sec[i,u]==sec[i,v]))


if __name__=="__main__":
    run(load(raw=True,industry=True))
