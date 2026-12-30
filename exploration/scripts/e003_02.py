"""E003 深入 1. 同股日排除两时段平价，市场扣除剔除三方。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .e003_01 import match
from .paired import panel, paired


def run(d):
    panel(d)
    h = d.daily
    codes = d.eligible.columns
    digits = codes.astype(str).str.extract(r"(\d{6})",expand=False)
    assert digits.notna().all()
    board = digits.str[:3].to_numpy()
    lag = h["float_mv"].shift(1).to_numpy(float)
    sect = h["industry"].to_numpy()
    prices = [h[k].to_numpy(float) for k in ("open","preclose","close")]
    o, p, c = prices
    ready = d.eligible.to_numpy() & pd.notna(sect) & np.isfinite(lag) & (lag>0)
    for x in prices:
        ready &= np.isfinite(x) & (x>0)
    print("code", codes[0], "boards",np.unique(board), "candidates", ready.sum())
    packs = []
    for i, t in enumerate(d.eligible.index):
        j = np.flatnonzero(ready[i])
        if not len(j):
            continue
        z = np.log(lag[i,j])
        m = match(sect[i,j], board[j], z, .02)
        if not len(m[0]):
            continue
        a, b, ctrl = j[m]

        r = pd.DataFrame({"day":t, "s":codes[a],"sector":sect[i,a]})
        ok = np.ones(len(r),bool)
        for label,v in [("night",np.log(o[i,j]/p[i,j])),("session",np.log(c[i,j]/o[i,j]))]:
            vals = v[m]
            ok &= (abs(vals)>=1e-7).all(axis=0)
            other = (v.sum()-vals.sum(axis=0))/(len(v)-3)
            for kind,y in [("raw", vals), ("net",vals-other)]:
                v0,v1,v2 = np.sign(np.where(abs(y)<1e-7,0,y))
                r[kind+label+"A"] = 0.5+v0*v1/2
                r[kind+label+"B"] = 0.5+v0*v2/2
        packs.append(r[ok])
    q = pd.concat(packs,ignore_index=True)
    print("common",len(q),q.s.nunique(),q.day.nunique(),flush=True)
    for kind in ("raw","net"):
        scores = []
        for label in ("night","session"):
            x,y = q[kind+label+"A"],q[kind+label+"B"]
            paired(q.day,q.s,x,y,kind+label,annual=False)
            scores.append(x-y)
        paired(q.day,q.s,scores[1],scores[0],kind+" difference")
        delta = scores[1]-scores[0]
        sec = delta.groupby(q.sector).agg(["sum","size","mean"])
        loo = (delta.sum()-sec["sum"])/(len(delta)-sec["size"])
        print("sectors pos/n", (sec["mean"]>0).sum(),len(sec),"loo",loo.min()*100,loo.max()*100)


if __name__=="__main__":
    run(load(industry=True,extra=("float_mv",)))
