"""第一轮，分钟汇总构成日信号。参数表列出预热期和附加字段。"""
import numpy as np

from factors.intraday import float_shares, minute_dispersion


def vwap_gap(data):
    """分钟末价相对全天 VWAP 的偏离，金额为元，成交量为股。"""
    amount = data["amount_sum"]
    volume = data["volume_sum"]
    vwap = amount.where(amount > 0) / volume.where(volume > 0)
    return data["minute_close"] / vwap - 1


def hhi(data):
    """241 根完整分钟线，成交股数样本方差的分母为 240。"""
    return 1 / 241 + 240 * minute_dispersion(data).pow(2)


def support_ratio(data):
    effective = data["effective_volume"]
    return data["support_volume"] / effective.where(effective > 0)


def turnover(data):
    shares = float_shares(data)
    volume = data["volume_sum"]
    return volume.where(volume > 0) / shares.where(shares > 0)


def m01_v1(data):
    return vwap_gap(data)


def m02_v1(data):
    concentration = hhi(data)
    return concentration / concentration.shift(1).rolling(20).mean() - 1


def m03_v1(data):
    return support_ratio(data).rolling(5).mean()


def m04_v1(data):
    impact = vwap_gap(data).abs() / np.sqrt(turnover(data))
    return impact.rolling(10).median()


def m05_v1(data):
    daily = data["close"].pct_change(fill_method=None)
    return hhi(data).rolling(20).corr(daily).replace([np.inf, -np.inf], np.nan)


SPECS = {
    "m01_v1": ("M01 v1 收盘偏离 VWAP", 0, ()),
    "m02_v1": ("M02 v1 成交集中度变化", 20, ()),
    "m03_v1": ("M03 v1 五日净支撑占比", 4, ()),
    "m04_v1": ("M04 v1 换手调整价格冲击", 9, ("float_mv",)),
    "m05_v1": ("M05 v1 集中度与收益相关性", 20, ()),
}


def m01_v2(data):
    """对比过去 20 日个股自身的偏离幅度，不回看当日以后的信息。"""
    gap = vwap_gap(data)
    scale = np.sqrt(gap.shift(1).pow(2).rolling(20).mean())
    return gap / scale.where(scale > 0)


SPECS["m01_v2"] = ("M01 v2 历史尺度偏离", 20, ())


def m01_v3(data):
    """以相对常态的成交放大程度确认当日偏离。"""
    rate = turnover(data)
    base = rate.shift(1).rolling(20).mean()
    return vwap_gap(data) * np.sqrt(rate / base.where(base > 0))


SPECS["m01_v3"] = ("M01 v3 放量确认偏离", 20, ("float_mv",))


def m01_v4(data):
    """放量代表价格发现时，缩量形成的偏离可能更容易回补。"""
    rate = turnover(data)
    base = rate.shift(1).rolling(20).mean()
    return vwap_gap(data) * np.sqrt(base / rate)


SPECS["m01_v4"] = ("M01 v4 缩量偏离", 20, ("float_mv",))


def m01_v5(data):
    """把缩量权重上界限制在 2，避免基准正常而当日成交极低时放大失真。"""
    rate = turnover(data)
    base = rate.shift(1).rolling(20).mean()
    return vwap_gap(data) * (2 * base / (base + rate))


SPECS["m01_v5"] = ("M01 v5 有界缩量偏离", 20, ("float_mv",))


def m03_v2(data):
    """以有效换手率平方根对净支撑占比加权，保留五日均值。"""
    activity = data["effective_volume"] / float_shares(data)
    return (support_ratio(data) * np.sqrt(activity.where(activity > 0))).rolling(5).mean()


SPECS["m03_v2"] = ("M03 v2 换手加权支撑", 4, ("float_mv",))


def m03_v3(data):
    """单日有效换手调整支撑，隔离历史平滑对 1 日组别的影响。"""
    activity = data["effective_volume"] / float_shares(data)
    return support_ratio(data) * np.sqrt(activity.where(activity > 0))


SPECS["m03_v3"] = ("M03 v3 当日换手加权支撑", 0, ("float_mv",))


def m03_v4(data):
    """单日支撑，正向信号在相对放量时衰减，负向信号保持原值。"""
    score = m03_v3(data)
    activity = data["effective_volume"] / float_shares(data)
    base = activity.shift(1).rolling(20).mean()
    ratio = activity / base.where(base > 0)
    attenuated = score / np.sqrt(ratio.clip(lower=1))
    return score.where(score <= 0, attenuated).where(ratio.notna())


SPECS["m03_v4"] = ("M03 v4 放量支撑衰减", 20, ("float_mv",))
