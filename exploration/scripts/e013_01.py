"""E013. 波动较大后次日及后续筛选资格的流失，完全保留失访为观察目标。"""
import numpy as np
from exploration.data import load
from .paired import panel,paired,shape


def choose(sets,fs,days):
    # 各方向合用一张冷却记录。事件到第五个后续交易日，合计六日。
    until = np.zeros(len(sets[0][0].columns),int)
    groups = [[],[]]
    for i in range(len(days)):
        for no,(active,base) in enumerate(sets):
            u = np.flatnonzero(active.iloc[i].values & (until<=i))
            v = np.flatnonzero(base.iloc[i].values & (until<=i))
            if not len(u) or not len(v):
                continue
            cost = np.zeros((len(u),len(v)))
            for f,w in fs:
                z = abs(f[i,u,None]-f[i,v])/w
                cost += np.where(z<=1,z,np.inf)
            x,y = np.where(np.isfinite(cost))
            for k in np.argsort(cost[x,y],kind="stable"):
                a,b = u[x[k]],v[y[k]]
                if until[a]<=i and until[b]<=i:
                    groups[no].append((i,a,b))
                    until[a]=until[b]=i+6
    return [np.array(g,dtype=int).T for g in groups]


def inputs(d):
    market = d.daily
    r = np.log(market["close"].astype(float)/market["preclose"])
    normal = np.log(market["high"].astype(float)/market["low"]).shift().rolling(20).mean()
    size = market["float_mv"].astype(float).shift()
    amount = market["amount"].astype(float).shift().rolling(20).median()
    fs = [(np.log(normal.to_numpy()),.20),(np.log(size.to_numpy()),.6),(np.log(amount.to_numpy()),.60)]
    ready = (normal>0)&(size>0)&(amount>0)
    sets = []
    for sign in (1,-1):
        active = ready&(sign*r>=.05)
        base = ready&(sign*r>=.01)&(sign*r<.02)
        print("candidates",sign,shape(active),shape(base))
        sets.append((active,base))
    return sets,fs


def report(d,triples):
    days,codes = d.eligible.axes
    e = d.eligible.to_numpy()
    for sign,(i,u,v) in zip((1,-1),triples):
        print("sign",sign,"all",len(i),codes[u].nunique(),codes[v].nunique(),days[i].nunique())
        for h in (1,2,5):
            valid = i+h<len(days)
            z = i[valid]+h
            a,b = u[valid],v[valid]
            print("observed",h,"censored",int((~valid).sum()),"control stocks",codes[b].nunique())
            paired(days[i[valid]],codes[a],~e[z,a],~e[z,b],"absent"+str(h),annual=h==1)
            if h>1:
                for j in (a,b):
                    lost = ~e[i[valid]+1,j]
                    print("among lost next, returned on",h, int(lost.sum()),int(e[z[lost],j[lost]].sum()))


def run(d):
    panel(d)
    sets,fs = inputs(d)
    report(d,choose(sets,fs,d.eligible.index))


if __name__=="__main__":
    run(load(extra=("float_mv",)))
