"""E063 深入 5。前差对称时，分开能否配对、搭配约束及距离优先。"""
from functools import lru_cache
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import logbp,report,segments,fmt
from .e036_05 import outside
from .e063_03 import recover
from .e063_04 import mirrors


def counts(edge,need):
    # 任一边每次最多用一个结点。小的一侧以位集合记录已用者。
    if len(edge)<edge.shape[1]:
        n,c,r = counts(edge.T,need)
        return n,r,c
    nr,nc = edge.shape
    neighbors = [[1<<int(j) for j in np.flatnonzero(line)] for line in edge]
    def legal(row,used):
        yield used
        if used.bit_count()<need:
            for bit in neighbors[row]:
                if not used&bit:
                    yield used|bit
    @lru_cache(None)
    def rest(row,used):
        size = used.bit_count()
        if size==need:
            return 1
        if nr-row<need-size:
            return 0
        return sum(rest(row+1,nxt) for nxt in legal(row,used))
    n = rest(0,0)
    assert n>0
    rows = [0]*nr
    cols = [0]*nc
    frontier = {0:1}
    for row in range(nr):
        new = {}
        for used,m in frontier.items():
            for nxt in legal(row,used):
                after = rest(row+1,nxt)
                if not after:
                    continue
                new[nxt] = new.get(nxt,0)+m
                if nxt!=used:
                    rows[row] += m*after
                    cols[(nxt^used).bit_length()-1] += m*after
        frontier = new
    assert sum(frontier.values())==n and sum(rows)==sum(cols)==need*n
    assert max(rows+cols)<=n
    rest.cache_clear()
    return n,rows,cols


def run(d):
    panel(d)
    (i,u,v),q = recover(d)
    h = d.daily
    sector = h["industry"].to_numpy()
    def values(x,lag=0):
        a = i+lag
        picked = np.zeros(sector.shape,bool)
        picked[a,u] = picked[a,v] = True
        def two(z):
            return np.column_stack((z[a,u]*q,z[a,v]*q))
        return np.stack([two(x),two(outside(x,sector,picked))],axis=1)
    day = logbp(h["close"],h["open"]).to_numpy()
    am = logbp(h["open"],h["close"].shift()).to_numpy()
    prev = np.stack([values(day,-j) for j in range(1,6)]).mean(axis=0)
    lead = prev[:,1,0]-prev[:,1,1]
    pairs = mirrors(i,q,lead)
    assert pairs.shape==(237,2)
    preGap = np.stack([values(am,-j) for j in range(1,6)]).mean(axis=0)
    g,p = segments(d)
    # 行为原配对，接下来是时段、原值或扣同行、事件或对照。
    y = np.stack([prev,values(am),values(day),values(g),values(p)],axis=1)
    valid = np.isfinite(y).all(axis=(1,2,3))
    ref = valid&np.isfinite(preGap).all(axis=(1,2))
    chosen = np.zeros(len(i),bool)
    chosen[pairs[valid[pairs].all(axis=1)].ravel()] = True
    print("coverage",len(i),np.isfinite(lead).sum(),np.isfinite(y[:,:3]).all(axis=(1,2,3)).sum(),
          ref.sum(),valid.sum(),chosen.sum(),(chosen&ref).sum(),(i+1==len(day)).sum())
    assert ref.sum()==1803 and chosen.sum()==470
    cell = 2*i+(q>0)
    signcell = 2*cell+(lead>0)
    same = valid&np.isin(cell,np.unique(cell[chosen]))
    assert not np.any(chosen&~same)
    assert np.array_equal(np.sort(cell[chosen&(lead>0)]),np.sort(cell[chosen&(lead<0)]))
    assert counts(np.ones((3,4),bool),2)==(36,[24]*3,[18]*4)
    exante = np.zeros(len(i),bool)
    visible = exante.copy()
    probs = np.zeros(len(i))
    forced = exante.copy()
    totals = []
    for g0 in np.unique(cell[chosen]):
        prior = (cell==g0)&np.isfinite(lead)
        group = (cell==g0)&same
        def links(mask):
            a,b = np.flatnonzero(mask&(lead>0)),np.flatnonzero(mask&(lead<0))
            return a,b,abs(lead[a,None]+lead[b])<=20
        a,b,edge = links(prior)
        exante[a] = edge.any(axis=1)
        exante[b] = edge.any(axis=0)
        a,b,edge = links(group)
        visible[a] = edge.any(axis=1)
        visible[b] = edge.any(axis=0)
        need = np.sum(chosen[a]).item()
        assert need==np.sum(chosen[b])
        n,r,c = counts(edge,need)
        ids = np.r_[a,b]
        probs[ids] = [x/n for x in r+c]
        forced[ids] = [x==n for x in r+c]
        totals.append((n,need,np.sum(forced[ids]),np.sum(edge),len(ids)))
    assert np.all(~visible|exante) and np.all(~forced|chosen)
    assert np.all(probs[chosen]>0)
    print("graphs",len(totals),sum(n==1 for n,*_ in totals),max(z[0] for z in totals),
          sum(k for n,k,f,m,o in totals),sum(m for n,k,f,m,o in totals),
          sum(f==2*k for n,k,f,m,o in totals),sum(k for n,k,f,m,o in totals if f==2*k))
    for name,w in (("base",same),("possible",same&exante),("seen",same&visible),
                   ("can",probs>0),("forced",forced),("chosen",chosen)):
        print("options",name,w.sum(),*[len(np.unique(x[w])) for x in (u,v,i)],
              (w&(q>0)).sum(),(w&(q<0)).sum())
    def expected(weights):
        out = np.full_like(y,np.nan)
        for g0 in np.unique(signcell[chosen]):
            pool = (signcell==g0)&same&(weights>0)
            pos = chosen&(signcell==g0)
            if weights is probs:
                assert abs(probs[pool].sum()-pos.sum())<1e-8
            out[pos] = np.average(y[pool],axis=0,weights=weights[pool].astype(float))
        return out
    stages = [expected(x) for x in (same,exante,visible,probs)]+[y]
    names = ("Base","Possible","Seen","Exact","Actual")
    rows = list(zip(names,stages))
    rows.extend((names[j]+"Step",stages[j]-stages[j-1]) for j in range(1,5))
    for name,x in rows:
        for part,ok in (("Both",chosen),("Up",chosen&(q>0)),("Down",chosen&(q<0))):
            for j,label in enumerate(("Pre","Open","Body","Gap","Post")):
                for k,ending in enumerate(("Raw","Net")):
                    if k==0 and (part!="Both" or j<3 or name.endswith("Step")):
                        continue
                    if j in (1,2) and (part!="Both" or name.endswith("Step")):
                        continue
                    a,b = x[ok,j,k].T
                    report(d,i[ok],u[ok],v[ok],a,b,name+part+label+ending,
                           detail=(j==4 and k==1),annual=(j==4 and k==1))


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
