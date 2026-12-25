"""第三轮，检验前两轮留下的五项分钟量价假设。"""
from factors.minute_path import paths
from factors.minute_research_r1 import hhi

SPECS = {}


def m11_v1(data):
    """用同向成交量差确认波动不对称，平价分钟的成交量仍计入分母。"""
    asymmetry, rv, flow = paths(data, "semivar", "rv", "tick_flow")
    confirmed = flow.where(asymmetry * flow > 0, 0.0).where(flow.notna())
    return 0.5 * (asymmetry + confirmed) * rv.where(rv > 0).pow(0.5)


SPECS["m11_v1"] = ("M11 v1 成交量确认波动", 0, ())


def _late_pressure(late, share):
    """沿用 m06_v5 的历史尺度，两项基准均截至前一交易日。"""
    base = share.shift(1).rolling(20).mean()
    typical = late.abs().shift(1).rolling(20).mean()
    scale = typical.where(typical >= -late, -late).where(typical.notna())
    return late + scale * ((share - base) / (share + base).where(base > 0))


def m12_v1(data):
    """尾盘涨跌含收盘竞价，成交份额的分子仅取 14:30 至 14:56。"""
    from factors.minute_segments_r3 import segments

    late, volume = segments(data, "late", "pre_volume")
    return _late_pressure(late, volume / data["volume_sum"].where(data["volume_sum"] > 0))


SPECS["m12_v1"] = ("M12 v1 尾盘剔除竞价成交", 20, ())


def m13_v1(data):
    """近 5 日分钟收益连续性与再前 20 日的差，避免两段窗口重叠。"""
    continuation, = paths(data, "continuation")
    return continuation.rolling(5).mean() - continuation.shift(5).rolling(20).mean()


SPECS["m13_v1"] = ("M13 v1 连续性相对变化", 24, ())


def m14_v1(data):
    """限成交股数高于当日中位数的分钟，按股数加权计算涨跌方向差。"""
    from factors.minute_segments_r3 import segments

    flow, = segments(data, "major_flow")
    return flow


SPECS["m14_v1"] = ("M14 v1 大成交分钟方向差", 0, ())


def m15_v1(data):
    """在完整的 20 个交易日中比较上涨、下跌两类日子的平均集中度。"""
    concentration = hhi(data)
    ret = data["close"].pct_change(fill_method=None)
    valid = concentration.notna() & ret.notna()

    def conditional_mean(mask):
        count = mask.rolling(20).sum()
        volume = concentration.where(mask, 0.0).rolling(20).sum()
        return volume / count.where(count > 0)

    diff = conditional_mean(ret > 0) - conditional_mean(ret < 0)
    return diff.where(valid.rolling(20).sum() == 20)


SPECS["m15_v1"] = ("M15 v1 涨跌日成交集中度差", 20, ())


def m12_v2(data):
    """价格和成交股数的尾盘区间都缩至 14:30 至 14:56。"""
    from factors.minute_segments_r3 import segments

    pre, volume = segments(data, "pre", "pre_volume")
    return _late_pressure(pre, volume / data["volume_sum"].where(data["volume_sum"] > 0))


SPECS["m12_v2"] = ("M12 v2 竞价前量价压力", 20, ())


def m12_v3(data):
    """半小时量价压力叠加最后撮合相对 14:56 末价的涨跌幅。"""
    from factors.minute_segments_r3 import segments

    late, volume, call = segments(data, "late", "pre_volume", "call")
    share = volume / data["volume_sum"].where(data["volume_sum"] > 0)
    return _late_pressure(late, share) + call


SPECS["m12_v3"] = ("M12 v3 竞价价格冲击", 20, ())


def _auction_data(data):
    """末 30 分钟收益、竞价前和竞价时各自的成交份额、竞价涨跌幅。"""
    from factors.minute_segments_r3 import segments

    late, v, auction, call = segments(data, "late", "pre_volume", "call_volume", "call")
    total = data["volume_sum"].where(data["volume_sum"] > 0)
    return late, v / total, auction / total, call


def m12_v4(data):
    """当竞价成交占比低于个股常态时，给竞价价格变化更多额外权重。"""
    late, share, auction, call = _auction_data(data)
    normal = auction.shift(1).rolling(20).mean()
    weight = normal / (auction + normal).where(normal > 0)
    return _late_pressure(late, share) + call * weight


SPECS["m12_v4"] = ("M12 v4 缩量竞价冲击", 20, ())


def m12_v5(data):
    """仅当竞价前后涨跌同向时，额外计入竞价收益。"""
    from factors.minute_segments_r3 import segments

    late, volume, pre, call = segments(data, "late", "pre_volume", "pre", "call")
    share = volume / data["volume_sum"].where(data["volume_sum"] > 0)
    return _late_pressure(late, share) + call.where(pre * call > 0, 0.0).where(pre.notna() & call.notna())


SPECS["m12_v5"] = ("M12 v5 竞价延续尾盘方向", 20, ())


def m12_v6(data):
    """收盘相对 14:30 至 14:56 成交均价的偏离，叠加尾盘压力。"""
    from factors.minute_segments_r3 import segments

    late, volume, amount = segments(data, "late", "pre_volume", "pre_amount")
    share = volume / data["volume_sum"].where(data["volume_sum"] > 0)
    vwap = amount.where(amount > 0) / volume.where(volume > 0)
    gap = data["minute_close"] / vwap - 1
    return _late_pressure(late, share) + gap


SPECS["m12_v6"] = ("M12 v6 收盘相对尾盘成交均价", 20, ())


def m11_v2(data):
    """波动、次数、成交方向一致时，按次数而非成交占比确定附加幅度。"""
    asymmetry, rv, flow, sign = paths(data, "semivar", "rv", "tick_flow", "tick_sign")
    aligned = (asymmetry * flow > 0) & (asymmetry * sign > 0)
    bonus = sign.where(aligned, 0.0).where(flow.notna() & sign.notna())
    return 0.5 * (asymmetry + bonus) * rv.where(rv > 0).pow(0.5)


SPECS["m11_v2"] = ("M11 v2 成交方向确认频次", 0, ())


def m11_v3(data):
    """成交方向超过等权分钟方向时，才确认同向压力。"""
    asymmetry, rv, flow, sign = paths(data, "semivar", "rv", "tick_flow", "tick_sign")
    excess = flow - sign
    aligned = (asymmetry * excess > 0) & (asymmetry * sign > 0)
    bonus = sign.where(aligned, 0.0).where(excess.notna())
    return 0.5 * (asymmetry + bonus) * rv.where(rv > 0).pow(0.5)


SPECS["m11_v3"] = ("M11 v3 扣除涨跌次数的成交确认", 0, ())


def m11_v4(data):
    """最近一周累积的同向压力，缺日不压缩日历。"""
    return m11_v2(data).rolling(5).mean()


SPECS["m11_v4"] = ("M11 v4 五日平均确认压力", 4, ())


def m11_v5(data):
    """当日和此前四日平均压力都向上时，计入此前的上行压力。"""
    today = m11_v2(data)
    previous = today.shift(1).rolling(4).mean()
    sustained = (today > 0) & (previous > 0)
    return (today + previous.where(sustained, 0.0)).where(previous.notna())


SPECS["m11_v5"] = ("M11 v5 连续上行压力", 4, ())


def m11_v6(data):
    """前四日以中位数代替均值，削弱单日极端上行压力的影响。"""
    today = m11_v2(data)
    typical = today.shift(1).rolling(4).median()
    sustained = (today > 0) & (typical > 0)
    return (today + typical.where(sustained, 0.0)).where(typical.notna())


SPECS["m11_v6"] = ("M11 v6 典型上行压力", 4, ())
