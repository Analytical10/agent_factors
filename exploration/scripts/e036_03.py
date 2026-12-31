"""E036 深入 2. 分开原匹配与加配中事件进出和对照变化的影响。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import report,segments,fmt
from .daily_pairs import match
from .e036_01 import setup


def pools(d):
    a,b,fs,q,attrs,aux = setup(d)
    old = dict(attrs)["old net"]
    R = dict(aux)["old R"]
    tight = fs+[(old,150),(np.log(R.where(R>0)),.4)]
    result = []
    for mode in (fs,tight):
        i,u,v = match(a,b,mode,5)
        z = {(ti,ei):ci for ti,ei,ci in zip(i,u,v)}
        assert len(z)==len(i)
        result.append(z)
    return result,q,attrs,aux


def run(d):
    panel(d)
    (wide,tight),q,attrs,aux = pools(d)
    common = set(wide)&set(tight)
    changed = {e for e in common if wide[e]!=tight[e]}
    print("initial,strict,common,changed",len(wide),len(tight),len(common),len(changed))
    G,P = segments(d)
    def show(keys,table,label,compare=False):
        if not keys:
            print("no keys",label)
            return
        i,u = np.asarray(sorted(keys)).T
        v = np.array([table[e] for e in sorted(keys)])
        s = q.to_numpy()[i,u]
        assert np.all(s==q.to_numpy()[i,v])
        if compare:
            u = np.array([wide[e] for e in sorted(keys)])
            assert (u!=v).all()
        a = [dict(aux)[nm].to_numpy()[i,u].mean() for nm in ("old multiple","old R","T L")]
        print("profile",label,len(i),int((s>0).sum()),fmt(*a))
        for nm,z in (("gap",G),("post",P)):
            x,y = s*z[i,u],s*z[i,v]
            report(d,i,u,v,x,y,label+" "+nm,annual=nm=="post",detail=nm=="post")
            if nm=="post" and not compare:
                for title,k in [("up",s>0),("down",s<0)]:
                    report(d,i[k],u[k],v[k],x[k],y[k],label+" "+title,annual=False,detail=False)
    show(common,wide,"both wide")
    show(common,tight,"both tight")
    show(set(wide)-common,wide,"only wide")
    show(set(tight)-common,tight,"only tight")
    show(common-changed,wide,"identical")
    show(changed,tight,"new minus old",True)
    for label,z in (("gap",G),("post",P)):
        rows = []
        for e in sorted(common):
            k,j = e
            c,r = wide[e],tight[e]
            row = q.iat[k,j]*np.array([z[k,j],z[k,c],z[k,r]])
            if np.isfinite(row).all():
                rows.append(row)
        if rows:
            a,b,c = np.asarray(rows).T
            print("triples",label,len(a),fmt(a.mean(),b.mean(),c.mean(),
                  (a-b).mean(),(a-c).mean(),(b-c).mean()))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
