"""E059 深入 4。原方向频率、绝对距离缩窄与固定步幅的共同反向。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import segments,report
from .e059_01 import data,triads
from .e059_02 import calendar


def parts(start,move):
    eps = 1e-8
    d = abs(start)
    end = start-move
    gain = d-abs(end)
    rev = d-abs(start+move)
    base = (gain+rev)/2
    diff = gain-base
    assert np.allclose(base,-np.maximum(abs(move)-d,0.),atol=eps)
    assert np.allclose(diff,np.sign(start)*np.clip(move,-d,d),atol=eps)
    hit = 100.*(gain>eps)
    null = .5*(hit+100.*(rev>eps))
    passed = (d>eps)&(np.sign(start)*end < -eps)
    return dict(start=d,end=abs(end),flipped=100.*(start< -eps),step=abs(move),move=move,
                toward=100.*(move>0),win=np.maximum(move,0.),loss=np.minimum(move,0.),
                now=100.*(np.sign(start)*move>eps),cross=100.*passed,over=100.*(passed&(gain<=eps)),
                gain=gain,base=base,excess=diff,hit=hit,null=null,more=hit-null)


def run(d):
    panel(d)
    f = data(d)
    g,p = segments(d)
    extra = (("old",120),("past",200),("price",.60),("amp",120),("relative",.60))
    for symbol,ex in (("B",()),("C",extra)):
        (i,a,u,v),_,_ = triads(d,f,extra=ex)
        common = np.logical_and.reduce([np.isfinite(g[i,j]+p[i,j]) for j in (a,u,v)])
        print("triple",symbol,len(i),common.sum(),len(np.unique(a[common])))
        assert common.sum()==(16854 if symbol=="B" else 3620)
        i,a,u,v = [x[common] for x in (i,a,u,v)]
        q = np.sign(f["net"][i,a]-f["net"][i,u])
        def relative(mat):
            return np.stack([q*(mat[i,j]-mat[i,a]) for j in (u,v)],axis=1)
        D = -relative(f["net"])
        assert (D>=100-1e-8).all()
        for tag,m in (("G",relative(g)),("P",relative(p))):
            z = parts(D,m)
            if tag=="P":
                d0 = np.mean(z["toward"][:,0]-z["toward"][:,1])
                assert abs(d0-(1.193 if symbol=="B" else 1.215))<.001
            def add(key,mask,label,detail):
                x,y = z[key][mask].T
                report(d,i[mask],u[mask],v[mask],x,y,label,detail=detail,annual=True)
                if detail:
                    calendar(d,i[mask],x,y,label)
            main = ("move","toward","gain","base","excess","hit","null","more")
            for key in z:
                add(key,np.ones(len(i),bool),symbol+tag+key,key in main)
            if tag=="P":
                for name,mask in (("Up",q>0),("Down",q<0)):
                    for key in ("move","gain","base","excess","hit","null","more"):
                        add(key,mask,symbol+tag+name+key,key in ("excess","more"))
            D -= m


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
