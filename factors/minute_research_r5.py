"""第五轮。用前四轮已有的分钟汇总，按完整交易日历计算日频信号。"""
from factors.minute_path import paths
from factors.minute_segments_r3 import segments
from factors.minute_research_r3 import _late_pressure, m11_v2, m15_v1

SPECS = {}


def _base_gap(data):
    """复用 M16 v4 的三项，以及 14:56 末价相对前 27 分钟 VWAP 的偏离。"""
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
    return pressure + gap + weight * (1 + gap) * call, gap


def m21_v1(data):
    """只对今日及此前均为正的竞价前偏离加入历史均值。"""
    base, gap = _base_gap(data)
    previous = gap.shift(1).rolling(4).mean()
    bonus = previous.where((gap > 0) & (previous > 0), 0.0)
    return (base + bonus).where(previous.notna())


SPECS["m21_v1"] = ("M21 v1 持续高于尾盘成本", 20, ())


def _balance(today):
    """依次处理此前四日，余额为零后，早先的负值不再冲减后续正值。"""
    balance = today.shift(4).clip(lower=0)
    for lag in (3, 2, 1):
        balance = (balance + today.shift(lag)).clip(lower=0)
    return balance / 4


def m22_v1(data):
    """沿用 M17 v5 的当日抵消规则，历史压力按时间顺序更新。"""
    today = m11_v2(data)
    return today + (_balance(today) + today.clip(upper=0)).clip(lower=0)


SPECS["m22_v1"] = ("M22 v1 按日抵消上行压力", 4, ())


def m23_v1(data):
    """近五日连续性均值相对再前二十日均值的绝对偏差，以旧窗口样本标准差计。"""
    cont, = paths(data, "continuation")
    baseline = cont.shift(5).rolling(20)
    scale = baseline.std(ddof=1)
    valid = (scale > 0) & (baseline.max() > baseline.min())
    return (cont.rolling(5).mean() - baseline.mean()).abs() / scale.where(valid)


SPECS["m23_v1"] = ("M23 v1 标准化连续性异常", 24, ())


def m24_v1(data):
    """大小成交方向相反时取大成交方向差，其余有效日计零。"""
    major, minor = segments(data, "major_flow", "minor_flow")
    signed = major.where(major * minor < 0, 0.0)
    return signed.where(major.notna() & minor.notna()).rolling(5).mean()


SPECS["m24_v1"] = ("M24 v1 分歧日大成交压力", 4, ())


def m25_v1(data):
    """对 M15 v1 按涨跌样本均衡度加权，平盘不计，任一侧为空则缺失。"""
    ret = data["close"].pct_change(fill_method=None)
    up = (ret > 0).rolling(20).sum()
    down = (ret < 0).rolling(20).sum()
    total = (up + down).where((up > 0) & (down > 0))
    return m15_v1(data) * (4 * up * down / total.pow(2))


SPECS["m25_v1"] = ("M25 v1 涨跌均衡调整集中度差", 20, ())


def m21_v2(data):
    """限制历史溢价的贡献，避免今日偏离刚过零时大幅加分。"""
    base, gap = _base_gap(data)
    previous = gap.shift(1).rolling(4).mean()
    cap = gap.clip(lower=0)
    bonus = previous.clip(lower=0).where(previous <= cap, cap)
    return (base + bonus).where(previous.notna())


SPECS["m21_v2"] = ("M21 v2 当日溢价封顶", 20, ())


def m21_v3(data):
    """竞价前溢价和包含竞价的综合压力都为正，才确认历史正偏离。"""
    base, gap = _base_gap(data)
    previous = gap.shift(1).rolling(4).mean()
    confirmed = (base > 0) & (gap > 0) & (previous > 0)
    return (base + previous.where(confirmed, 0.0)).where(previous.notna())


SPECS["m21_v3"] = ("M21 v3 尾盘压力确认溢价", 20, ())


def m21_v4(data):
    """与 v1 对称，仅加入连续折价时的负历史项。"""
    base, gap = _base_gap(data)
    previous = gap.shift(1).rolling(4).mean()
    discount = previous.where((gap < 0) & (previous < 0), 0.0)
    return (base + discount).where(previous.notna())


SPECS["m21_v4"] = ("M21 v4 持续低于尾盘成本", 20, ())


def m21_v5(data):
    """保留折价一侧，仅在收盘竞价继续涨价时恢复历史溢价。"""
    base, gap = _base_gap(data)
    call, = segments(data, "call")
    previous = gap.shift(1).rolling(4).mean()
    discount = (gap < 0) & (previous < 0)
    premium = (gap > 0) & (previous > 0) & (call > 0)
    return (base + previous.where(discount | premium, 0.0)).where(previous.notna())


SPECS["m21_v5"] = ("M21 v5 竞价续涨确认历史溢价", 20, ())


def m21_v6(data):
    """保留折价一侧，仅在竞价回落但未跌破尾盘 VWAP 时加入历史溢价。"""
    base, gap = _base_gap(data)
    call, = segments(data, "call")
    previous = gap.shift(1).rolling(4).mean()
    discount = (gap < 0) & (previous < 0)
    close_gap = gap + (1 + gap) * call
    premium = (gap > 0) & (previous > 0) & (call < 0) & (close_gap > 0)
    return (base + previous.where(discount | premium, 0.0)).where(previous.notna())


SPECS["m21_v6"] = ("M21 v6 竞价回落后保留溢价", 20, ())


def m22_v2(data):
    """上行余额仅在当日为正时计入，贡献不超过当日压力。"""
    today = m11_v2(data)
    balance = _balance(today)
    limit = today.clip(lower=0)
    return (today + balance.where(balance <= limit, limit)).where(balance.notna())


SPECS["m22_v2"] = ("M22 v2 当日上行确认余额", 4, ())


def m22_v3(data):
    """只看今日上行方向，不对时间有序的历史余额额外限幅。"""
    today = m11_v2(data)
    balance = _balance(today)
    return (today + balance.where(today > 0, 0.0)).where(balance.notna())


SPECS["m22_v3"] = ("M22 v3 正值日保留上行余额", 4, ())


def m22_v4(data):
    """沿用 v2 的限幅，昨日仍然向上才保留历史项。"""
    today = m11_v2(data)
    balance = _balance(today)
    limit = today.clip(lower=0)
    bonus = balance.where(balance <= limit, limit).where(today.shift(1) > 0, 0.0)
    return (today + bonus).where(balance.notna())


SPECS["m22_v4"] = ("M22 v4 昨日上行确认余额", 4, ())


def m22_v5(data):
    """历史日越近权重越高，正负压力按同一权重抵消。"""
    today = m11_v2(data)
    balance = today.shift(4).clip(lower=0)
    for lag in (3, 2, 1):
        balance = (balance + (5 - lag) * today.shift(lag)).clip(lower=0)
    balance = balance / 10
    limit = today.clip(lower=0)
    return (today + balance.where(balance <= limit, limit)).where(balance.notna())


SPECS["m22_v5"] = ("M22 v5 近期压力加权抵消", 4, ())


def m22_v6(data):
    """历史与当日正压力越大，另一项的边际影响越大，贡献不超过两者任一。"""
    today = m11_v2(data)
    balance = _balance(today)
    positive = today.clip(lower=0)
    total = balance + positive
    bonus = (balance * positive / total.where(total > 0)).where(total != 0, 0.0)
    return today + bonus


SPECS["m22_v6"] = ("M22 v6 上行余额平滑限幅", 4, ())
