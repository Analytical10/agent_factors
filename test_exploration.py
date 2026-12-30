"""探索专用接口的边界与对齐检查。测试数据均在项目临时目录内合成。"""
from contextlib import redirect_stdout
from io import StringIO
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from config import ROOT
from exploration import data
from market import FLAGS
from minute import GRID


class ExplorationTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".agent_runtime/tmp"
        self.folder = base / f"exploration-{uuid4().hex}"
        self.assertEqual(self.folder.resolve().parent, base)
        self.folder.mkdir()
        self.addCleanup(shutil.rmtree, self.folder)
        self.enterContext(patch.object(data, "BASIC", self.folder))
        self.enterContext(patch.object(data, "MINUTES", self.folder))
        self.days = pd.to_datetime(["2023-12-27", "2023-12-28", "2023-12-29"])
        self.codes = pd.Index(["600010.SH", "000002.SZ", "600011.SH", "000004.SZ"],
                              name="S_INFO_WINDCODE")
        a, b, c, _ = self.codes
        self.adj = self.folder / "stock_adj_price/data_by_date"
        self.raw = self.folder / "stock_eod_price/data_by_date"
        tables = self.folder / "local_huge_table"
        self.adj.mkdir(parents=True)
        self.raw.mkdir(parents=True)
        tables.mkdir()
        for n, day in enumerate(self.days):
            name = f"{day:%Y-%m-%d}.pickle"
            frame = pd.DataFrame(dict(
                TRADE_DT=str(day.date()), S_DQ_VOLUME=10., S_DQ_AMOUNT=20.,
                S_DQ_ADJOPEN=10. + n, S_DQ_ADJCLOSE=[11.+n, 22.+n, 33.+n, 44.+n],
                S_DQ_ADJHIGH=50., S_DQ_ADJLOW=5., S_DQ_ADJPRECLOSE=9.,
                S_DQ_ADJFACTOR=1., is_ST=False, S_DQ_TRADESTATUS="交易", S_DQ_CLOSE=6.
            ), index=self.codes)
            if n == 1:
                frame = frame.iloc[::-1]
            for path in (self.adj, self.raw):
                frame.to_pickle(path / name)
        # 如果加载器偷读前后日，解码会失败。
        for outside in ("2018-12-31", "2024-01-02"):
            (self.adj / f"{outside}.pickle").write_bytes(b"outside")
        for key, members in (("hs300", [a, a, a]), ("zz500", [b, c, b])):
            pd.DataFrame([members], columns=self.days).to_pickle(tables / f"{key}成分总表.pickle")
        for key, name in FLAGS.items():
            tags = pd.DataFrame(np.nan, index=self.days, columns=self.codes)
            if key == "limit":
                tags.loc[self.days[1], a] = 1
            tags.iloc[::-1].to_pickle(tables / f"{name}.pickle")
        mv = pd.DataFrame(100., index=self.days, columns=self.codes)
        mv.to_pickle(tables / "total_mv.pickle")

    def test_dates_fail_closed(self):
        with patch.object(data, "load_market") as market:
            for bad in ("2018-12-31", "2024-01-01", "2023-01-01 12:35",
                        "2020-01-01T00:00:00Z", pd.NaT):
                with self.assertRaises(ValueError):
                    data.load(bad, bad)
            with self.assertRaises(ValueError):
                data.load(self.days[-1], self.days[0])
            with self.assertRaises(ValueError):
                data.load(extra=("unknown",))
            with self.assertRaisesRegex(ValueError, "缺少复权交易日"):
                (self.adj / "2023-12-28.pickle").unlink()
                data.load()
            market.assert_not_called()

    def test_calendar_does_not_skip_a_minute_only_day(self):
        for folder in (self.raw, self.adj):
            (folder / "2023-12-28.pickle").unlink()
        (self.folder / "20231228.parquet").touch()
        with self.assertRaisesRegex(ValueError, "2023-12-28"):
            data.load()

    def test_reject_extra_settlement_days(self):
        original = data.load_market

        def extended(*args, **kwargs):
            history, pool, prices, audit = original(*args, **kwargs)
            prices.loc[pd.Timestamp("2024-01-02")] = 100.
            return history, pool, prices, audit

        with patch.object(data, "load_market", side_effect=extended):
            with self.assertRaisesRegex(ValueError, "未对齐"):
                data.load()

    def test_pool_and_event_boundary(self):
        out = StringIO()
        with redirect_stdout(out):
            result = data.load(raw=True, extra=("total_mv",))
        self.assertNotIn("2024", out.getvalue())
        self.assertTrue(result.eligible.index.equals(self.days))
        self.assertEqual(result.audit["入池"].tolist(), [2, 1, 2])
        a, b, c, other = self.codes
        self.assertNotIn(other, result.eligible)
        for frame in result.daily.values():
            self.assertTrue(frame.where(~result.eligible).isna().all().all())
        self.assertEqual(result.daily["close"].loc[self.days[1], c], 34.)
        self.assertEqual(result.daily["raw_close"].iloc[0][a], 6.)
        self.assertEqual(result.daily["total_mv"].iloc[0][b], 100.)
        self.assertTrue(result.daily["preclose"].iloc[0].isna().all())
        self.assertTrue(result.after("close", 1).isna().all().all())
        self.assertEqual(result.after("close", 2).iloc[0][a], 13.)
        self.assertTrue(result.after("close", 2).iloc[1:].isna().all().all())
        for bad in (-1, 0, 1.5, True):
            with self.assertRaises(ValueError):
                result.after("open", bad)
        short = data.load(self.days[0], self.days[1])
        self.assertTrue(short.after("close", 2).isna().all().all())
        self.assertFalse(short.eligible.iloc[-1][a])

    def test_industry_uses_local_snapshot_and_masks(self):
        def load(path, days, codes):
            self.assertEqual(path, ROOT / ".agent_runtime/zx_ind1.h5")
            return pd.DataFrame(12., index=days, columns=codes)
        with patch.object(data, "load_industry", side_effect=load):
            result = data.load(industry=True)
        pd.testing.assert_frame_equal(result.daily["industry"].notna(), result.eligible)

    def test_minute_grid_and_universe(self):
        result = data.load()
        day = self.days[0]
        ticks = day + pd.to_timedelta(GRID, unit="m")
        rows = [pd.DataFrame(dict(ts=ticks, symbol=code, Close=price, Open=price,
                                  Volume=20, Turnover=100., count=5))
                for code, price in zip(self.codes, [11., 22., 33., 44.])]
        path = self.folder / "20231227.parquet"
        a, b, c, _ = self.codes

        def write(parts):
            pd.concat(parts).sample(frac=1, random_state=7).to_parquet(path, index=False)

        write(rows)
        bars = result.minutes(day, extra=("open", "count"))
        self.assertEqual(bars["close"].shape, (241, 2))
        self.assertTrue(bars["close"].index.equals(ticks))
        self.assertTrue(bars["close"][a].eq(11.).all())
        self.assertTrue(bars["open"][b].eq(22.).all())
        self.assertNotIn(c, bars["close"])
        self.assertEqual(bars["count"].iloc[0][b], 5)
        rows[1].iloc[1, 0] = ticks[0]
        write(rows)
        self.assertTrue(result.minutes(day)["volume"][b].isna().all())
        write([rows[0].iloc[:-1], *rows[1:]])
        self.assertTrue(result.minutes(day)["close"].isna().all().all())
        write(rows[2:])
        self.assertTrue(result.minutes(day)["close"].isna().all().all())
        for bad in ("2024-01-02", "2018-12-31", "2023-12-22"):
            with self.assertRaises(ValueError):
                result.minutes(bad)
        with self.assertRaises(FileNotFoundError):
            result.minutes(self.days[1])
