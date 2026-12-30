"""E024. 同等两日位移是否仍有可比的重入日开收路径。"""
import numpy as np
from exploration.data import load
from .e024_01 import sets,follow
from .paired import panel
from .daily_pairs import match
from .event_paths import report,logbp,fmt


def run(d):
    panel(d)
    t,s = d.eligible.axes
    a,b,fs,two,L=sets(d)
    i,u,v=match(a,b,fs,3)
    assert len(i)==1296
    q = np.sign(two.to_numpy()[i,u])
    body = logbp(d.daily["close"],d.daily["open"]).to_numpy()
    x,y = q*body[i,u],q*body[i,v]
    for name,sel in [("all",np.ones(len(i),bool)),("up",q>0),("down",q<0)]:
        report(d,i[sel],u[sel],v[sel],x[sel],y[sel],"T body "+name)
        m = (abs(x-y)<=100)&sel
        print(name,"both direction count",sum((x<0)&sel),sum((y<0)&sel),"within 100",m.sum())
    alt = fs+[(body,100)]
    idx = match(a,b,alt,3)
    print("joint",len(idx[0]))
    follow(d,idx,fs,two,L)


if __name__=="__main__":
    run(load(extra=("float_mv",),industry=True))
