"""两端非末期失访对照，只算抵消可见总差的临界值，不填补价格。"""
import numpy as np


def loss(d,i,u,v,q,f,label):
    t = d.eligible.index
    q = np.broadcast_to(np.asarray(q,float),i.shape)
    for name,k in [("all",np.ones(len(i),bool)),("up",q>0),("down",q<0)]:
        tail = k&(i+1>=len(t))
        use = k&~tail
        if not use.any():
            continue
        x,y = (q[use]*f[i[use],a[use]] for a in (u,v))
        a,b = np.isfinite(x),np.isfinite(y)
        missing = (~a).sum()+(~b).sum()
        # 未观察事件端按 +s、未观察对照端按 -s 时的相抵点。
        known = x[a].sum()-y[b].sum()
        print("loss",label,name,"nonterminal,only x missing,only y missing,both missing,tail",
              int(use.sum()),int(np.sum(~a&b)),int(np.sum(a&~b)),int(np.sum(~a&~b)),int(tail.sum()),
              "legs,breakpoint",int(missing),round(-known/missing,3) if missing else None)
