"""第二轮，检验交易时段及分钟量价路径。"""
from factors.minute_path import paths
from factors.minute_tail import tail_return


def m06_v1(data):
    late, = paths(data, "late")
    return late


def m07_v1(data):
    share, = paths(data, "late_share")
    return share - share.shift(1).rolling(20).mean()


def m08_v1(data):
    flow, = paths(data, "tick_flow")
    return flow


def m09_v1(data):
    asymmetry, = paths(data, "semivar")
    return asymmetry


def m10_v1(data):
    continuation, = paths(data, "continuation")
    return continuation.rolling(5).mean()


SPECS = {
    "m06_v1": ("M06 v1 尾盘半小时收益", 0, ()),
    "m07_v1": ("M07 v1 尾盘成交份额变化", 20, ()),
    "m08_v1": ("M08 v1 涨跌分钟成交差", 0, ()),
    "m09_v1": ("M09 v1 分钟波动不对称", 0, ()),
    "m10_v1": ("M10 v1 分钟连续性", 4, ()),
}


def m06_v2(data):
    """尾盘占比低于过去常态时，放大价格压力，权重不超过 2。"""
    late, share = paths(data, "late", "late_share")
    base = share.shift(1).rolling(20).mean()
    weight = 2 * base.where(base > 0) / (base + share).where(base + share > 0)
    return late * weight


SPECS["m06_v2"] = ("M06 v2 尾盘缩量反转", 20, ())


def m06_v3(data):
    """只对尾盘下跌时的成交份额作调整，保留上行压力。"""
    late, share = paths(data, "late", "late_share")
    base = share.shift(1).rolling(20).mean()
    weight = 2 * base / (base + share).where(base + share > 0)
    return late.where(late >= 0, late * weight).where(base > 0)


SPECS["m06_v3"] = ("M06 v3 仅调整尾盘下跌", 20, ())


def m06_v4(data):
    """用过去的典型振幅将成交份额偏离换算到与收益相同的尺度。"""
    late, share = paths(data, "late", "late_share")
    base = share.shift(1).rolling(20).mean()
    scale = late.abs().shift(1).rolling(20).mean()
    surprise = (share - base) / (share + base).where(base > 0)
    return late + scale * surprise


SPECS["m06_v4"] = ("M06 v4 尾盘交易拥挤", 20, ())


def m06_v5(data):
    """常态用历史绝对收益校准，跌幅超过常态时按实际跌幅调整。"""
    late, share = paths(data, "late", "late_share")
    base = share.shift(1).rolling(20).mean()
    typical = late.abs().shift(1).rolling(20).mean()
    scale = typical.where(typical >= -late, -late).where(typical.notna())
    return late + scale * ((share - base) / (share + base).where(base > 0))


SPECS["m06_v5"] = ("M06 v5 下跌幅度与拥挤", 20, ())


def m06_v6(data):
    """按尾盘自身的换手变化校准，区分尾盘放量和其他时段缩量。"""
    from factors.intraday import float_shares

    late, share = paths(data, "late", "late_share")
    rate = share * data["volume_sum"] / float_shares(data)
    base = rate.shift(1).rolling(20).mean()
    typical = late.abs().shift(1).rolling(20).mean()
    scale = typical.where(typical >= -late, -late).where(typical.notna())
    return late + scale * ((rate - base) / (rate + base).where(base > 0))


SPECS["m06_v6"] = ("M06 v6 尾盘换手冲击", 20, ("float_mv",))


def m06_v8(data):
    """尾盘 10 分钟收益，14:59 末价相对 14:49 末价。"""
    return tail_return(data, 10)


def m06_v9(data):
    """尾盘 5 分钟收益，14:59 末价相对 14:54 末价。"""
    return tail_return(data, 5)


SPECS["m06_v8"] = ("M06 v8 尾盘 10 分钟收益", 0, ())
SPECS["m06_v9"] = ("M06 v9 尾盘 5 分钟收益", 0, ())


def m09_v2(data):
    """用当日已实现波动率给波动不对称比例加权。"""
    asymmetry, rv = paths(data, "semivar", "rv")
    return asymmetry * rv.where(rv > 0).pow(0.5)


SPECS["m09_v2"] = ("M09 v2 波动幅度加权", 0, ())


def m09_v3(data):
    """将当日波动与个股过去 20 日的常态比较，有界加权。"""
    asymmetry, rv = paths(data, "semivar", "rv")
    vol = rv.where(rv > 0).pow(0.5)
    base = vol.shift(1).rolling(20).mean()
    return asymmetry * (2 * vol / (vol + base).where(base > 0))


SPECS["m09_v3"] = ("M09 v3 相对波动冲击", 20, ())


def m09_v4(data):
    """扣除等权分钟的方向差，突出大幅变动与平常涨跌次数的偏离。"""
    asymmetry, rv, sign = paths(data, "semivar", "rv", "tick_sign")
    return (asymmetry - sign) * rv.where(rv > 0).pow(0.5)


SPECS["m09_v4"] = ("M09 v4 扣除涨跌频次", 0, ())


def m09_v5(data):
    """等权结合按平方收益和按分钟计数的方向差，保留当天波动尺度。"""
    asymmetry, rv, sign = paths(data, "semivar", "rv", "tick_sign")
    return (asymmetry + sign) * 0.5 * rv.where(rv > 0).pow(0.5)


SPECS["m09_v5"] = ("M09 v5 波动与频次同向", 0, ())


def m09_v6(data):
    """只在分钟涨跌次数与波动方向一致时计入频次项。"""
    asymmetry, rv, sign = paths(data, "semivar", "rv", "tick_sign")
    aligned = sign.where(asymmetry * sign > 0, 0.0).where(sign.notna())
    return (asymmetry + aligned) * 0.5 * rv.where(rv > 0).pow(0.5)


SPECS["m09_v6"] = ("M09 v6 同向频次确认", 0, ())
