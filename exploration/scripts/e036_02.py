"""E036 深入 1. 旧日价格冲击相近时，成交差与靠近后的折返。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .e036_01 import setup,describe


def run(d):
    panel(d)
    a,b,fs,q,attrs,aux = setup(d)
    old = dict(attrs)["old net"]
    R = dict(aux)["old R"]
    fs = fs+[(old,150),(np.log(R.where(R>0)),.4)]
    describe(d,match(a,b,fs,5),q,attrs,aux)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
