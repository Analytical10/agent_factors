"""第四轮，分钟量价压力、交易连续性及成交分布。"""
from factors.minute_research_r1 import hhi
from factors.minute_research_r3 import _late_pressure, m11_v2, m13_v1
from factors.minute_segments_r3 import segments

SPECS = {}


def _tail(data):
    """半小时压力、竞价前末价对前 27 分钟 VWAP 的偏离、竞价收益。"""
    late, vol, amount, call = segments(data, "late", "pre_volume", "pre_amount", "call")
    total = data["volume_sum"]
    pressure = _late_pressure(late, vol / total.where(total > 0))
    vwap = amount.where(amount > 0) / vol.where(vol > 0)
    before = data["minute_close"] / (1 + call)
    return pressure, before / vwap - 1, call


def m16_v1(data):
    """仅在附加项中去掉收盘竞价的价格变动。"""
    pressure, gap, _ = _tail(data)
    return pressure + gap


SPECS["m16_v1"] = ("M16 v1 竞价前成本偏离", 20, ())


def _up_days(today):
    """此前四日的正值天数，缺失不当作零。"""
    up = (today > 0).astype(float).where(today.notna())
    return up.shift(1).rolling(4).sum()


def m17_v1(data):
    """按此前四日上行压力的频次给今天的正信号加权。"""
    today = m11_v2(data)
    count = _up_days(today)
    return today + today.clip(lower=0) * count / 4


SPECS["m17_v1"] = ("M17 v1 上行压力天数", 4, ())


def m18_v1(data):
    """对个股分钟收益连续性的近期变化取绝对值。"""
    return m13_v1(data).abs()


SPECS["m18_v1"] = ("M18 v1 连续性双侧异常", 24, ())


def m19_v1(data):
    """按成交股数大小分两侧，各侧量加权方向差相减。"""
    major, minor = segments(data, "major_flow", "minor_flow")
    return major - minor


SPECS["m19_v1"] = ("M19 v1 大小成交方向差", 0, ())


def m20_v1(data):
    """完整的 20 个交易日内分别取两侧中位数，平盘不属于任一侧。"""
    concentration = hhi(data)
    ret = data["close"].pct_change(fill_method=None)
    valid = concentration.notna() & ret.notna()
    up = concentration.where(ret > 0).rolling(20, min_periods=1).median()
    down = concentration.where(ret < 0).rolling(20, min_periods=1).median()
    return (up - down).where(valid.rolling(20).sum() == 20)


SPECS["m20_v1"] = ("M20 v1 涨跌日集中度中位差", 20, ())


def m16_v2(data):
    """竞价涨跌与已有成本偏离反向时，更新至收盘偏离。"""
    pressure, gap, call = _tail(data)
    change = (1 + gap) * call
    return pressure + gap + change.where(gap * call < 0, 0.0)


SPECS["m16_v2"] = ("M16 v2 竞价逆向修正", 20, ())


def m16_v3(data):
    """逆向时用收盘偏离，同向时按竞价股数占尾盘份额更新。"""
    late, vol, amount, call, auction = segments(
        data, "late", "pre_volume", "pre_amount", "call", "call_volume"
    )
    pressure = _late_pressure(late, vol / data["volume_sum"].where(data["volume_sum"] > 0))
    vwap = amount.where(amount > 0) / vol.where(vol > 0)
    gap = data["minute_close"] / (1 + call) / vwap - 1
    fraction = auction / (auction + vol).where(auction + vol > 0)
    weight = fraction.where(gap * call >= 0, 1.0)
    return pressure + gap + weight * (1 + gap) * call


SPECS["m16_v3"] = ("M16 v3 同向竞价按成交加权", 20, ())


def m16_v4(data):
    """同样的成交价跳动，在竞价量低于常态时增加权重。"""
    late, vol, amount, call, auction = segments(
        data, "late", "pre_volume", "pre_amount", "call", "call_volume"
    )
    total = data["volume_sum"].where(data["volume_sum"] > 0)
    pressure = _late_pressure(late, vol / total)
    vwap = amount.where(amount > 0) / vol.where(vol > 0)
    gap = data["minute_close"] / (1 + call) / vwap - 1
    share = auction / total
    normal = share.shift(1).rolling(20).mean()
    weight = 2 * normal / (share + normal).where(normal > 0)
    return pressure + gap + weight * (1 + gap) * call


SPECS["m16_v4"] = ("M16 v4 缩量竞价与成本偏离", 20, ())


def m16_v5(data):
    """去掉竞价量对连续交易成交份额的机械影响，保留 v4 的竞价权重。"""
    late, vol, amount, call, auction = segments(
        data, "late", "pre_volume", "pre_amount", "call", "call_volume"
    )
    total = data["volume_sum"].where(data["volume_sum"] > 0)
    continuous = total - auction
    pressure = _late_pressure(late, vol / continuous.where(continuous > 0))
    vwap = amount.where(amount > 0) / vol.where(vol > 0)
    gap = data["minute_close"] / (1 + call) / vwap - 1
    share = auction / total
    normal = share.shift(1).rolling(20).mean()
    weight = 2 * normal / (share + normal).where(normal > 0)
    return pressure + gap + weight * (1 + gap) * call


SPECS["m16_v5"] = ("M16 v5 竞价前独立量基准", 20, ())


def m16_v6(data):
    """竞价前的偏离和此前四日同向时，加入历史平均偏离。"""
    late, vol, amount, call, auction = segments(
        data, "late", "pre_volume", "pre_amount", "call", "call_volume"
    )
    total = data["volume_sum"].where(data["volume_sum"] > 0)
    pressure = _late_pressure(late, vol / total)
    vwap = amount.where(amount > 0) / vol.where(vol > 0)
    gap = data["minute_close"] / (1 + call) / vwap - 1
    share = auction / total
    normal = share.shift(1).rolling(20).mean()
    weight = 2 * normal / (share + normal).where(normal > 0)
    previous = gap.shift(1).rolling(4).mean()
    base = pressure + gap + weight * (1 + gap) * call
    return (base + previous.where(previous * gap > 0, 0.0)).where(previous.notna())


SPECS["m16_v6"] = ("M16 v6 持续成本偏离", 20, ())


def m17_v2(data):
    """将过去四日的正值按四个交易日摊开，保留方向出现次数的影响。"""
    today = m11_v2(data)
    up = today.shift(1).clip(lower=0).rolling(4).mean()
    return (today + up.where(today > 0, 0.0)).where(up.notna())


SPECS["m17_v2"] = ("M17 v2 上行压力累计幅度", 4, ())


def m17_v3(data):
    """历史压力加成不超过今天上行压力，消除零附近的跳变。"""
    today = m11_v2(data)
    up = today.shift(1).clip(lower=0).rolling(4).mean()
    limit = today.clip(lower=0)
    bonus = up.where(up <= limit, limit)
    return (today + bonus).where(up.notna())


SPECS["m17_v3"] = ("M17 v3 当日幅度约束", 4, ())


def m17_v4(data):
    """用今日正值与历史正部均值的几何平均衡量持续性。"""
    today = m11_v2(data)
    up = today.shift(1).clip(lower=0).rolling(4).mean()
    return today + (today.clip(lower=0) * up).pow(0.5)


SPECS["m17_v4"] = ("M17 v4 上行压力几何平均", 4, ())


def m17_v5(data):
    """当日压力转负时先抵消过去的上行部分，直到历史贡献降至零。"""
    today = m11_v2(data)
    up = today.shift(1).clip(lower=0).rolling(4).mean()
    remaining = (up + today.clip(upper=0)).clip(lower=0)
    return today + remaining


SPECS["m17_v5"] = ("M17 v5 上行压力逐步抵消", 4, ())


def m17_v6(data):
    """过去四日先以负值抵消正值，再以今天的下行压力消化剩余净值。"""
    today = m11_v2(data)
    net = today.shift(1).rolling(4).mean()
    remaining = (net + today.clip(upper=0)).clip(lower=0)
    return today + remaining


SPECS["m17_v6"] = ("M17 v6 净上行压力抵消", 4, ())
