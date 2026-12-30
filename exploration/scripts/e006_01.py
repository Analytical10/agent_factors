"""E006. 从开盘已知的最近整元水平看，当日对应极值是更常停在整元还是相邻档。"""
import numpy as np
from exploration.data import load
from .paired import paired,panel,shape


def prices(d):
    h = d.daily
    close = h["close"].astype(float)
    raw = h["raw_close"].astype(float)
    mult = raw*100/close
    rounded = []
    for field in ("open","high","low","preclose","close"):
        x = h[field].astype(float)*mult
        ok = (x>0)&np.isfinite(x)&((x-x.round()).abs()<=.02)
        rounded.append(x.round().where(ok))
    return rounded


def sample(d):
    o,h,l,p,c = prices(d)
    target = 100*((o+50)//100)
    move = target-o
    # 以开盘预设目标，方向确定后只观察对应一侧的极值。
    eligible = (target>0)&(move.abs()>=5)&(move.abs()<=45)&((move.abs()+2)<=.03*o)
    valid = (h>=o)&(l<=o)&(h>=c)&(l<=c)
    print("grid",shape(o.notna()),"ready",shape(eligible),"bad",shape(eligible&~valid))
    return o,h,l,p,c,target,move,eligible,valid


def summary(t,s,edge):
    count = [(edge==i).sum() for i in range(-2,3)]
    print("k=-2,-1,0,1,2",count)
    paired(t,s,edge==0,(abs(edge)==1)/2,"exact vs adjacent")
    paired(t,s,edge==0,(abs(edge)==2)/2,"exact vs two",annual=False)


def run(d):
    panel(d)
    o,h,l,p,c,target,move,eligible,valid = sample(d)
    for sign in (1,-1):
        mask = eligible&(move*sign>0)
        print("sign",sign,"n",shape(mask),"lost",shape(mask&~valid))
        i,j = np.where(mask&valid)
        delta = ((h if sign>0 else l)-target)*sign
        summary(mask.index[i],mask.columns[j],delta.to_numpy()[i,j])


if __name__=="__main__":
    run(load(raw=True))
