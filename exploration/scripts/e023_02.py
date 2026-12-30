"""E023. 限制收盘相对位置和开收变动，匹配后核对两段价格差。"""
import numpy as np
from exploration.data import load
from .paired import panel
from .daily_pairs import match
from .event_paths import logbp
from .e023_01 import price_data,diagnose


def run(d):
    panel(d)
    a,b,fs,dist,pos,R = price_data(d)
    body = logbp(d.daily["close"],d.daily["open"])
    extra = [(pos,.1),(body,40)]
    print("position and body")
    idx = match(a,b,fs+extra,1)
    diagnose(d,idx,fs,dist,pos,R)


if __name__=="__main__":
    run(load(raw=True,industry=True))
