"""持续探索的只读入口。仅提供 2019–2023 年逐日中证 800 筛选池内的观测。"""
from contextlib import redirect_stdout
from dataclasses import dataclass

import pandas as pd

from config import BASIC, MINUTES, ROOT
from market import check_axes, load_market
from minute import FIELDS, GRID, aggregate
from neutralization import load_industry

__all__ = ["load", "ExplorationData", "START", "END"]

START = pd.Timestamp("2019-01-01")
END = pd.Timestamp("2023-12-31")
_INDUSTRY = ROOT / ".agent_runtime/zx_ind1.h5"
_OPTIONAL = {"open": "Open", "high": "High", "low": "Low", "count": "count"}


def _date(value):
    day = pd.Timestamp(value)
    if (pd.isna(day) or day.tz is not None or day != day.normalize()
            or not START <= day <= END):
        raise ValueError("探索日期须为 2019–2023 年内的无时区自然日")
    return day


def _calendar(start, end):
    # 不调用回测日历，避免自动预热和向后追加 21 个结算日。
    lo, hi = _date(start), _date(end)
    if lo > hi:
        raise ValueError("起始日不能晚于截止日")

    def dates(folder):
        source = BASIC / folder / "data_by_date"
        return {p.stem for p in source.glob("????-??-??.pickle")
                if f"{lo:%Y-%m-%d}" <= p.stem <= f"{hi:%Y-%m-%d}"}

    adjusted = dates("stock_adj_price")
    # 若两种日线同时缺失，也要防止把分钟文件仍在的交易日当成休市。
    minute_days = {f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:]}"
                   for p in MINUTES.glob("????????.parquet")
                   if p.stem.isdigit() and f"{lo:%Y%m%d}" <= p.stem <= f"{hi:%Y%m%d}"}
    missing = (dates("stock_eod_price") | minute_days) - adjusted
    if missing:
        raise ValueError(f"缺少复权交易日 {sorted(missing)[:5]}，不能跨缺日观察")
    if not adjusted:
        raise ValueError("区间内无交易日")
    return pd.DatetimeIndex(sorted(adjusted))


@dataclass(frozen=True)
class ExplorationData:
    """日表同轴，缺测和未入池均留空。分钟表按需逐日读取。"""

    daily: dict[str, pd.DataFrame]
    eligible: pd.DataFrame
    audit: pd.DataFrame

    def after(self, field, sessions):
        """对齐到事件日 T 的 T+n 观测。仅用于事后描述，不改变 T 日入池资格。"""
        if type(sessions) is not int or sessions < 1:
            raise ValueError("后续交易日数须为正整数")
        # 在完整交易日轴上移动，不跨缺测补值，不向请求区间之外取价。
        return self.daily[field].shift(-sessions).where(self.eligible)

    def minutes(self, day, *, extra=()):
        """返回 {字段: 时间×当日入池代码}。含竞价共 241 行，价格未复权，量额为股、元。"""
        day = _date(day)
        if day not in self.eligible.index:
            raise ValueError("该日不在已加载的交易日内")
        extra = tuple(extra)
        if set(extra) - _OPTIONAL.keys() or len(extra) != len(set(extra)):
            raise ValueError("分钟附加字段仅支持不重复的 open、high、low、count")

        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        mask = self.eligible.loc[day]
        codes = mask.index[mask]
        grid = pd.DatetimeIndex(day + pd.to_timedelta(GRID, unit="m"), name="ts")
        names = {"close": "Close", "volume": "Volume", "amount": "Turnover"}
        names.update({key: _OPTIONAL[key] for key in extra})
        path = MINUTES / f"{day:%Y%m%d}.parquet"
        with pq.ParquetFile(path) as f:
            table = f.read(columns=[*FIELDS, *(_OPTIONAL[k] for k in extra)])
        symbols = table["symbol"]
        table = table.filter(pc.is_in(symbols, value_set=pa.array(codes, type=symbols.type)))
        # 复用正式框架对代码、时点、量额和收盘价的整日校验。先按代码剔除坏行，
        # 再用真实 (ts, symbol) 构造表，不能假定不同日期的文件列序一致。
        valid = aggregate(table, day)["minute_close"].dropna().index if len(table) else []
        if not len(valid):
            return {k: pd.DataFrame(index=grid, columns=codes, dtype=float) for k in names}
        frame = table.to_pandas()
        frame = frame[frame["symbol"].isin(valid)]
        values = frame.set_index(["ts", "symbol"])[list(names.values())].unstack("symbol")
        return {key: values[col].reindex(index=grid, columns=codes) for key, col in names.items()}


def load(start=START, end=END, *, raw=False, extra=(), industry=False):
    """加载闭区间。支持 raw_close、附加市值及本地中信一级行业，绝不自动延长区间。"""
    extra = tuple(extra)
    if set(extra) - {"total_mv", "float_mv"} or len(set(extra)) != len(extra):
        raise ValueError("日线附加字段仅支持不重复的 total_mv、float_mv")
    days = _calendar(start, end)
    # 宽表按原格式整表解码。屏蔽其整表覆盖日期打印，只对外提供请求日和入池列。
    with redirect_stdout(None):
        history, eligible, price_axis, audit = load_market(days, days, root=BASIC, raw=raw, extra=extra)
    check_axes(eligible, price_axis, *history.values())
    if not eligible.index.equals(days) or not audit.index.equals(days):
        raise ValueError("筛选池或审计日期与探索交易日不符")
    del price_axis
    codes = eligible.columns[eligible.any()]
    pool = eligible.loc[:, codes].copy()
    daily = {k: v.loc[:, codes].where(pool) for k, v in history.items()}
    # 首日的前收来自请求区间之前，避免通过派生字段带入区间外观测。
    daily["preclose"].iloc[0, :] = float("nan")
    if industry:
        daily["industry"] = load_industry(_INDUSTRY, days, codes).where(pool)
    return ExplorationData(daily, pool, audit)
