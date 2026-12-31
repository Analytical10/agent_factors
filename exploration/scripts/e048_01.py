"""E048。两日折返至起点附近，相对成交更集中在哪一日与次开后的变化。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match,balance
from .event_paths import logbp,segments,paths,report
from .missing_legs import loss
from .e046_01 import count,decompose


def setup(d):
    h = d.daily
    cl,op,raw,v = (h[x].astype(float) for x in ("close","open","raw_close","volume"))
    v = v.where(v>0)
    r = logbp(cl,cl.shift())
    g = logbp(op,cl.shift())
    move = logbp(cl,op)
    adj = logbp(cl/raw,(cl/raw).shift()).abs()
    clean = (adj<=.1)&(adj.shift()<=.1)
    leg = (r.abs()>=100)&(r.abs()<=500)
    both = clean&leg&(r.shift().abs()>=100)&(r.shift().abs()<=500)&(r*r.shift()<0)
    total = r+r.shift()
    back = both&(total.abs()<=60)
    part = 100*v/(v+v.shift())
    print("clean,opposite,back",*[count(x.to_numpy()) for x in (clean,both,back)])
    late = (back&(part>=60)).to_numpy()
    early = (back&(part<=40)).to_numpy()
    print("without history",count(late),count(early))
    q = np.sign(r.to_numpy())
    def logs(x):
        return np.log(x.where(x>0)).to_numpy()
    def along(x):
        return q*x.to_numpy()
    amp = logbp(h["high"],h["low"])
    base = v.shift(2).rolling(20).median()
    past = logbp(cl.shift(2),cl.shift(7))
    vs = (v+v.shift())/(2*base)
    f = {"legT":along(r),"legB":along(r.shift()),"total":along(total),
         "share":part.to_numpy(),"volume":logs(vs),"hist":logs(amp.shift(2).rolling(20).mean()),
         "size":logs(h["float_mv"].astype(float).shift(2)),"price":logs(raw.shift(2)),
         "cash":logs(h["amount"].astype(float).shift(2).rolling(20).median()),
         "old":along(past),"ampB":amp.shift().to_numpy(),"ampT":amp.to_numpy(),
         "openB":along(g.shift()),"dayB":along(move.shift()),"openT":along(g),"dayT":along(move),
         "multB":(v.shift()/base).to_numpy(),"multT":(v/base).to_numpy()}
    fs = [(f[name],w) for name,w in (("legT",80),("legB",80),("hist",.45),("volume",.6),("size",1.6))]
    ready = np.isfinite(sum(x for x,_ in fs))
    a,b = late&ready,early&ready
    print("ready",count(a),count(b))
    for side in (1,-1):
        print("direction",side,count(a&(q==side)),count(b&(q==side)))
    return a,b,q,fs,f


def observe(d,idx,q,f):
    i,u,v = idx
    print("matches",len(i))
    if not len(i):
        return
    sign = q[i,u]
    assert np.array_equal(sign,q[i,v]) and (f["share"][i,u]>=60).all() and (f["share"][i,v]<=40).all()
    used = np.zeros(q.shape,bool)
    used[i,u] = used[i,v] = True
    assert used.sum()==2*len(i) and not any((used[s:]&used[:-s]).any() for s in (1,2))
    balance(i,u,v,[(k,f[k]) for k in ("legT","legB","total","hist","volume","size","price","ampT","ampB")])
    for key,z in f.items():
        report(d,i,u,v,z[i,u],z[i,v],key,annual=key in ("share","ampB","ampT","total","old"),detail=False)
    g,p = segments(d)
    groups = tuple((k,mask) for k,mask in (("up",sign>0),("down",sign<0)) if mask.any())
    ok = paths(d,i,u,v,sign,parts=(g,p),groups=groups)
    for key,z in (("gap",g),("post",p)):
        loss(d,i,u,v,sign,z,key)
    for key,take in (("seen",ok),("unseen",~ok&(i+1<len(g)))):
        if take.any():
            for fld in ("legT","total","ampT","share","volume"):
                z = f[fld]
                report(d,i[take],u[take],v[take],z[i[take],u[take]],z[i[take],v[take]],
                       key+" "+fld,detail=False,annual=False)
    decompose(d,idx,sign,g,p)


def run(d):
    panel(d)
    a,b,q,fs,f = setup(d)
    idx = match(a,b,fs,2,equal=q)
    observe(d,idx,q,f)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
