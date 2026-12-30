"""E018 深入 2. 同一批配对，按对照盘中是否也触及界线区分。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e018_01 import inputs,pair
from .paired import paired,panel


def run(d):
    panel(d)
    c,y,R,A,L = inputs(d)
    amt = d.daily["amount"].astype(float)
    delta = 100*np.log(amt/amt.shift()).to_numpy()
    for sign in (1,-1):
        i,u,v = pair(d,sign,c,y,R,A,L)
        history = c.shift().rolling(60)
        level = history.max() if sign==1 else history.min()
        edge = d.daily["high" if sign==1 else "low"]
        diff = sign*np.log(edge/level).to_numpy()[i,v]
        print("invalid edge",sum(~np.isfinite(diff)))
        for tag,m in (("touch",diff>=-1e-7),("short",diff< -1e-7)):
            ix,a,b = i[m],u[m],v[m]
            print(tag,"ctrl stocks",c.columns[b].nunique())
            z = L.to_numpy()
            print("level means",100*z[ix,a].mean(),100*z[ix,b].mean())
            x,y0 = delta[ix,a],delta[ix,b]
            paired(c.index[ix],c.columns[a],x,y0,tag+" change",scale=1)
            s = pd.Series(x-y0,index=c.columns[a]).groupby(level=0).mean()
            print("stock mean pos n",s.mean(),(s>0).sum(),len(s))


if __name__=="__main__":
    run(load())
