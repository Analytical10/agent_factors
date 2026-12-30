"""E010 深入 1. 互换样本及均值定义。"""
from exploration.data import load
from .e010_01 import contrast
from .paired import panel


def run(d):
    panel(d)
    for reverse,anchor in ((True,"median"),(False,"mean"),(True,"mean")):
        contrast(d,reverse=reverse,anchor=anchor)


if __name__=="__main__":
    run(load())
