"""E025 深入 1. 换算比例改变与不变者在相近开盘及日内变动下的次日表现。"""
from exploration.data import load
from .e025_02 import inputs,describe
from .event_paths import logbp
from .daily_pairs import match
from .paired import panel


def run(d):
    panel(d)
    a,b,fs,move = inputs(d)
    h = d.daily
    gap = logbp(h["open"],h["close"].shift())
    body = logbp(h["close"],h["open"])
    alt = fs+[(gap,40),(body,60)]
    describe(d,match(a,b,alt,1),alt,move,detail=False)


if __name__=="__main__":
    run(load(raw=True,extra=("float_mv",),industry=True))
