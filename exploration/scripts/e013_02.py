"""E013 深入 1. 同时控制事件日振幅和相对成交。"""
import numpy as np
from exploration.data import load
from .e013_01 import inputs, choose,report
from .e002_01 import relative
from .paired import panel


def run(d):
    panel(d)
    sets,fs = inputs(d)
    amp = np.log(d.daily["high"].astype(float)/d.daily["low"])
    fs.extend([(np.log(amp.where(amp>0).to_numpy()),.20),
               (relative(d.daily["amount"]).to_numpy(),.35)])
    triples = choose(sets,fs,d.eligible.index)
    for i,u,v in triples:
        print("postmatch mean signed /abs log gaps",
              [(float((x[i,u]-x[i,v]).mean()),float(abs(x[i,u]-x[i,v]).mean())) for x,w in fs])
    report(d,triples)


if __name__=="__main__":
    run(load(extra=("float_mv",)))
