"""E019 深入 1 的前台重试入口，明确重新载入修复后的空样本检查。"""
from importlib import reload
from exploration.data import load
from . import e019_04


def run(d):
    reload(e019_04).run(d)


if __name__=="__main__":
    run(load())
