"""第六轮分钟量价研究。所有窗口按未压缩的交易日历滚动。"""
from factors.minute_path import paths
from factors.minute_segments_r3 import segments
from factors.minute_research_r1 import hhi
from factors.minute_research_r3 import _late_pressure, m11_v2
from factors.minute_research_r5 import _balance

SPECS = {}


def _tail_terms(data):
    """返回 M16 v4 原值、竞价前偏离、竞价收益和含竞价的收盘偏离。"""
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
    base = pressure + gap + weight * (1 + gap) * call
    return base, gap, call, gap + (1 + gap) * call


def m26_v1(data):
    """竞价后仍在尾盘 VWAP 下方，才计入先前的平均折价。"""
    base, gap, _, closing = _tail_terms(data)
    past = gap.shift(1).rolling(4).mean()
    discount = (gap < 0) & (past < 0) & (closing < 0)
    return (base + past.where(discount, 0.0)).where(past.notna())


SPECS["m26_v1"] = ("M26 v1 收盘折价确认", 20, ())


def _up_terms(data):
    """单日上行压力、前四日按时间抵消的余额、前四日上行天数。"""
    today = m11_v2(data)
    count = (today > 0).astype(float).where(today.notna()).shift(1).rolling(4).sum()
    return today, _balance(today), count


def _limit(today, balance):
    cap = today.clip(lower=0)
    return balance.where(balance <= cap, cap).where(balance.notna())


def m27_v1(data):
    """至少两个上行日才确认，历史贡献不超过当日正压力。"""
    today, balance, count = _up_terms(data)
    bonus = _limit(today, balance).where(count >= 2, 0.0)
    return (today + bonus).where(count.notna())


SPECS["m27_v1"] = ("M27 v1 多日上行确认", 4, ())


def m28_v1(data):
    """两段连续性均值差的绝对值减去旧窗口波动，负值也保留。"""
    cont, = paths(data, "continuation")
    old = cont.shift(5).rolling(20)
    return (cont.rolling(5).mean() - old.mean()).abs() - old.std(ddof=1)


SPECS["m28_v1"] = ("M28 v1 连续性变化扣除波动", 24, ())


def m29_v1(data):
    """大成交净跌、小成交净涨时保留大成交方向，其他有效日为零。"""
    major, minor = segments(data, "major_flow", "minor_flow")
    signal = major.where((major < 0) & (minor > 0), 0.0)
    return signal.where(major.notna() & minor.notna()).rolling(5).mean()


SPECS["m29_v1"] = ("M29 v1 分歧日大成交净跌", 4, ())


def m30_v1(data):
    """相对集中度差乘涨跌样本均衡度，平盘不计入任一侧。"""
    concentration = hhi(data)
    ret = data["close"].pct_change(fill_method=None)
    full = (concentration.notna() & ret.notna()).rolling(20).sum().eq(20)

    def side(mask):
        count = mask.rolling(20).sum()
        average = concentration.where(mask, 0.0).rolling(20).sum() / count.where(count > 0)
        return count, average

    up, x = side(ret > 0)
    down, y = side(ret < 0)
    total = x + y
    relative = (x - y) / total.where(total > 0)
    weight = 4 * up * down / (up + down).where(up + down > 0).pow(2)
    return (relative * weight).where(full)


SPECS["m30_v1"] = ("M30 v1 相对集中度差", 20, ())


def m26_v2(data):
    """当竞价修复部分折价时，按仍未修复的比例保留历史项。"""
    base, gap, _, closing = _tail_terms(data)
    past = gap.shift(1).rolling(4).mean()
    fraction = (closing / gap.where(gap < 0)).clip(lower=0, upper=1)
    discount = past.clip(upper=0) * fraction.where(gap < 0, 0.0)
    return base + discount


SPECS["m26_v2"] = ("M26 v2 按未修复折价加权", 20, ())


def m26_v3(data):
    """以收盘实际折价幅度约束此前四日的贡献。"""
    base, gap, _, closing = _tail_terms(data)
    past = gap.shift(1).rolling(4).mean()
    discount = past.where(past >= closing, closing).clip(upper=0)
    return (base + discount.where(gap < 0, 0.0)).where(past.notna())


SPECS["m26_v3"] = ("M26 v3 收盘折价限幅", 20, ())


def m26_v4(data):
    """历史与当日折价都按收盘对竞价前成交成本计算。"""
    base, gap, _, closing = _tail_terms(data)
    past = closing.shift(1).rolling(4).mean()
    discount = past.where(past >= closing, closing).clip(upper=0)
    return (base + discount.where(gap < 0, 0.0)).where(past.notna())


SPECS["m26_v4"] = ("M26 v4 历史收盘折价限幅", 20, ())


def m26_v5(data):
    """不要求竞价前已经折价，只以收盘偏离及历史偏离判断。"""
    base, gap, _, closing = _tail_terms(data)
    past = gap.shift(1).rolling(4).mean()
    discount = past.where(past >= closing, closing).clip(upper=0)
    return (base + discount).where(past.notna())


SPECS["m26_v5"] = ("M26 v5 纳入竞价新增折价", 20, ())


def m26_v6(data):
    """取此前四日竞价前偏离中位数，仍以今日收盘折价限幅。"""
    base, gap, _, closing = _tail_terms(data)
    past = gap.shift(1).rolling(4).median()
    discount = past.where(past >= closing, closing).clip(upper=0)
    return (base + discount.where(gap < 0, 0.0)).where(past.notna())


SPECS["m26_v6"] = ("M26 v6 历史折价中位数", 20, ())


def m27_v2(data):
    """按四日内正压力的出现频率连续缩放历史项。"""
    today, balance, count = _up_terms(data)
    return today + _limit(today, balance) * (count / 4)


SPECS["m27_v2"] = ("M27 v2 上行频率加权", 4, ())


def m27_v3(data):
    """以此前四日第二大的正压力限制加成，正值少于两个时上限为零。"""
    today = m11_v2(data)
    past = today.shift(1).clip(lower=0).rolling(4)
    second = past.quantile(0.75, interpolation="lower")
    bonus = _limit(today, _balance(today))
    return today + bonus.where(bonus <= second, second)


SPECS["m27_v3"] = ("M27 v3 第二大上行压力限幅", 4, ())


def m27_v4(data):
    """余额归零时同步清零上行天数，只保留最新一段的确认。"""
    today = m11_v2(data)
    balance = today.shift(4).clip(lower=0)
    count = (balance > 0).astype(float)
    for lag in (3, 2, 1):
        pressure = today.shift(lag)
        balance = (balance + pressure).clip(lower=0)
        count = (count + (pressure > 0)).where(balance > 0, 0.0)
    bonus = _limit(today, balance / 4).where(count >= 2, 0.0)
    return (today + bonus).where(balance.notna())


SPECS["m27_v4"] = ("M27 v4 余额归零后重新计数", 4, ())


def m27_v5(data):
    """此前四日内至少有一对相邻正值，才计入上行余额。"""
    today = m11_v2(data)
    positive = today > 0
    pair = positive.shift(1, fill_value=False) & positive.shift(2, fill_value=False)
    confirmed = pair.rolling(3).max().eq(1)
    balance = _balance(today)
    bonus = _limit(today, balance).where(confirmed, 0.0)
    return (today + bonus).where(balance.notna())


SPECS["m27_v5"] = ("M27 v5 相邻两日上行确认", 4, ())


def m27_v6(data):
    """至少两次正压力且四日合计为正时，才对今日上行加成。"""
    today, balance, count = _up_terms(data)
    net = today.shift(1).rolling(4).sum()
    confirmed = (count >= 2) & (net > 0)
    bonus = _limit(today, balance).where(confirmed, 0.0)
    return (today + bonus).where(net.notna())


SPECS["m27_v6"] = ("M27 v6 四日净压力确认", 4, ())
