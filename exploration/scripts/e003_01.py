"""E003. 同板块、近流通市值的同行与异业参照，两种时段的方向一致率。"""
import numpy as np
import pandas as pd
from exploration.data import load
from .paired import panel, paired


def match(ind, board, size, jitter):
    # 同板块内按昨流通市值升序，同行取最近，异业按与同行相同的绝对规模差配对。
    focus, peer, other = [], [], []
    for b in np.unique(board):
        pool = np.flatnonzero(board==b)
        order = pool[np.argsort(size[pool], kind="stable")]
        x = size[order]
        sectors = ind[order]
        for i, sid in enumerate(order):
            low, high = np.searchsorted(x,[x[i]-0.25,x[i]+0.25])
            k = np.arange(low,high)
            same = k[(k!=i)&(sectors[k]==ind[sid])]
            diff = k[sectors[k]!=ind[sid]]
            if not len(same) or not len(diff):
                continue
            p = same[np.argmin(np.abs(x[same]-x[i]))]
            dist = abs(x[p]-x[i])
            loss = np.abs(np.abs(x[diff]-x[i])-dist)
            pick = loss.argmin()
            if loss[pick]>jitter:
                continue
            focus.append(sid)
            peer.append(order[p])
            other.append(order[diff[pick]])
    return np.array([focus,peer,other],dtype=int)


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
        r = pd.DataFrame({"day":t, "s":codes[a], "p":codes[b], "u":codes[ctrl],
                          "dp":abs(z[m[1]]-z[m[0]]), "dc":abs(z[m[2]]-z[m[0]])})
        for label,v in [("night",np.log(o[i,j]/p[i,j])),("session",np.log(c[i,j]/o[i,j]))]:
            v0,v1,v2 = np.sign(np.where(abs(v)<1e-7,0,v))[m]
            r[label+"A"] = 0.5+v0*v1/2
            r[label+"B"] = 0.5+v0*v2/2
            r[label+"T"] = (v0==0)|(v1==0)|(v2==0)
        packs.append(r)
    df = pd.concat(packs,ignore_index=True)
    print("peers",df.p.nunique(),df.u.nunique(),"mean distance",df.dp.mean(),df.dc.mean())
    for label in ("night","session"):
        a,b = df[label+"A"],df[label+"B"]
        paired(df.day,df.s,a,b,label)
        ok = ~df[label+"T"]
        paired(df.day[ok],df.s[ok],a[ok],b[ok],"nonzero",annual=False)
    paired(df.day,df.s,df.sessionA-df.sessionB,df.nightA-df.nightB,"session minus night")


if __name__=="__main__":
    run(load(industry=True,extra=("float_mv",)))
