"""在回测前检查截面可用性。仅使用信号日的值和资格，所有结果留在内存。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from evaluation import assign_groups
from market import check_axes


@dataclass
class SignalQuality:
    """daily 按阶段和日期索引，summary 按阶段，yearly 按阶段和年份。"""

    daily: pd.DataFrame
    summary: pd.DataFrame
    yearly: pd.DataFrame


def _daily(score, pool_size):
    # 与正式评测共用平均秩分组。少于十人时十组均为空，保留这一天。
    groups = assign_groups(score)
    counts = pd.DataFrame({f"Q{i}": groups.eq(i).sum(axis=1) for i in range(1, 11)})
    daily = pd.DataFrame(index=score.index)
    daily["eligible"] = pool_size
    daily["finite"] = score.count(axis=1)
    daily["coverage"] = daily["finite"] / pool_size.where(pool_size > 0)

    # 用原值判断同分，避免从十组人数倒推，也不对残差做二次舍入。
    distinct = []
    largest = []
    for row in score.to_numpy():
        _, freq = np.unique(row[np.isfinite(row)], return_counts=True)
        distinct.append(len(freq))
        largest.append(freq.max(initial=0))

    daily["unique"] = distinct
    valid_count = daily["finite"].where(daily["finite"] > 0)
    daily["max_tie_ratio"] = np.asarray(largest) / valid_count
    daily["zero_ratio"] = score.eq(0).sum(axis=1) / valid_count
    daily["valid_signal"] = daily["unique"] >= 2
    daily["empty_groups"] = counts.eq(0).sum(axis=1)
    daily["complete_groups"] = daily["empty_groups"].eq(0)
    return pd.concat([daily, counts], axis=1)


def _summary(daily):
    """日等权，两个日期比例均以全部输入日为分母。偏离参考值只作提示。"""
    def median(name):
        values = daily[name].dropna()
        return values.median() if len(values) else np.nan

    stats = {
        "days": len(daily),
        "empty_pool_days": int(daily["eligible"].eq(0).sum()),
        "no_signal_days": int(daily["finite"].eq(0).sum()),
        "median_coverage": median("coverage"),
        "valid_day_ratio": daily["valid_signal"].mean(),
        "complete_group_ratio": daily["complete_groups"].mean(),
        "median_max_tie_ratio": median("max_tie_ratio"),
        "median_zero_ratio": median("zero_ratio"),
        "median_unique": median("unique"),
        "median_empty_groups": median("empty_groups"),
    }
    review = []
    for metric, threshold, label in (
        ("median_coverage", 0.90, "股票覆盖率偏低"),
        ("valid_day_ratio", 0.95, "有效信号日偏少"),
        ("complete_group_ratio", 0.90, "完整分组日偏少"),
    ):
        if pd.isna(stats[metric]):
            review.append("无入池股票可检查覆盖率")
        elif stats[metric] < threshold:
            review.append(label)
    if pd.isna(stats["median_max_tie_ratio"]):
        review.append("无有效值可检查同分")
    elif stats["median_max_tie_ratio"] > 0.20:
        review.append("同分集中")
    stats["review"] = tuple(review)
    return stats


def check_signal_quality(factor, eligible, *, neutralized=None):
    """检查同轴的日期 × 股票表。可传入正式口径的中性残差，另列一组统计。

    factor 和 neutralized 只含信号日，不能先删掉无信号日。eligible 为当日
    布尔入池表。剔除非有限值和池外值，保留真实的零。无分母的比例留空。
    返回 SignalQuality，不读取行情、收益或文件，不给出通过或淘汰决定。
    """
    stages = {"raw": factor}
    if neutralized is not None:
        stages["neutralized"] = neutralized
    if not all(isinstance(x, pd.DataFrame) for x in (eligible, *stages.values())):
        raise TypeError("信号和入池资格均须为 DataFrame")
    check_axes(eligible, *stages.values())
    if (eligible.empty or not isinstance(eligible.index, pd.DatetimeIndex)
            or eligible.index.hasnans or eligible.columns.hasnans):
        raise ValueError("需要非空信号日和股票代码，日期须为 DatetimeIndex")
    if not all(pd.api.types.is_bool_dtype(t) for t in eligible.dtypes) or eligible.isna().any().any():
        raise ValueError("入池资格须为无缺失的布尔表")

    mask = eligible.to_numpy(dtype=bool)
    pool_size = mask.sum(axis=1)
    daily, summary, yearly = {}, {}, {}
    raw_valid = None
    for stage, frame in stages.items():
        if any(t.kind not in "biuf" for t in frame.dtypes):
            raise TypeError("信号值须为实数")
        values = frame.to_numpy(dtype=float, na_value=np.nan, copy=True)
        valid = mask & np.isfinite(values)
        if raw_valid is None:
            raw_valid = valid
        elif (valid & ~raw_valid).any():
            raise ValueError("中性化后出现原始信号缺失的入池值")
        values[~valid] = np.nan
        score = pd.DataFrame(values, index=frame.index, columns=frame.columns)
        days = _daily(score, pd.Series(pool_size, index=frame.index))
        daily[stage] = days
        summary[stage] = _summary(days)
        for year, part in days.groupby(days.index.year):
            yearly[stage, year] = _summary(part)

    return SignalQuality(
        pd.concat(daily, names=["stage", "date"]),
        pd.DataFrame.from_dict(summary, orient="index").rename_axis("stage"),
        pd.DataFrame.from_dict(yearly, orient="index").rename_axis(["stage", "year"]),
    )
