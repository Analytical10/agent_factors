"""E051 深入 1。互换行业识别和复核股，同时限制识别组内离散与极端偏离。"""
from exploration.data import load
from .paired import panel
from .e051_01 import frame,describe,pair,observe


def run(d):
    panel(d)
    f,w,axes = frame(d,1)
    for label,z in f.groupby("broad"):
        describe(z,w,"broad" if label else "narrow")
    base = {"scale":15,"outside":75,"nA":3}
    for label,limits in (("swap",base),("tight",dict(base,spread=50,maxabs=100))):
        x,y = pair(f,limits)
        observe(f,w,axes,x,y,tag=label)


if __name__=="__main__":
    run(load(industry=True))
