"""E063 深入 4。固定四股对照出现的日历，拆开日期、符号和具体配对的影响。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .event_paths import logbp,report,segments,fmt
from .e036_05 import outside
from .e063_03 import recover
from .e063_04 import mirrors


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
    def expected(group):
        result = np.full_like(y,np.nan)
        for j in np.unique(group[chosen]):
            pool = same&(group==j)
            take = chosen&(group==j)
            assert take.sum()<=pool.sum()
            result[take] = y[pool].mean(axis=0)
        return result
    byday = expected(cell)
    bysign = expected(signcell)
    for label,mask in (("ref",ref),("all",valid),("same",same),("picked",chosen)):
        a = np.unique(cell[mask],return_counts=True)[1]
        print("sample",label,mask.sum(),*[len(np.unique(z[mask])) for z in (u,v,i)],
              (mask&(q>0)).sum(),(mask&(q<0)).sum(),len(a),a.max())
    rows = (("Ref",ref,y),("All",valid,y),("Same",same,y),("Dates",chosen,byday),
            ("Signs",chosen,bysign),("Linked",chosen,y),("SignStep",chosen,bysign-byday),
            ("PickStep",chosen,y-bysign),("Within",chosen,y-byday))
    for name,m,x in rows:
        for part,ok in (("Both",m),("Up",m&(q>0)),("Down",m&(q<0))):
            for j,label in enumerate(("Pre","Open","Body","Gap","Post")):
                for k,ending in enumerate(("Raw","Net")):
                    if k==0 and j<3:
                        continue
                    if name.endswith("Step") or name=="Within":
                        if not (k==1 and j in (0,3,4)):
                            continue
                    if part!="Both" and j in (1,2):
                        continue
                    a,b = x[ok,j,k].T
                    report(d,i[ok],u[ok],v[ok],a,b,name+part+label+ending,
                           detail=(j==4 and k==1),annual=(j==4 and k==1))
    for part,mask in (("Both",chosen),("Up",chosen&(q>0)),("Down",chosen&(q<0))):
        for gname,group in (("Dates",cell),("Signs",signcell)):
            one = cant = 0
            for j in np.unique(group[mask]):
                n = np.sum(mask&(group==j))
                avail = np.sum(same&(group==j))
                one += int(avail==1)*n
                cant += int(avail==n)*n
            print("forced",part,gname,mask.sum(),one,cant)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
