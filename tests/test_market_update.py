"""增量行情：交易所日历为准，预期交易日 0 行则失败。"""

import pandas as pd
import pytest

from DailyUpdates.data_fetcher.stock_data_updater import StockDataUpdater


class _Store:
    def __init__(self, latest="2026-09-02", local_days=None):
        self.latest = latest
        self.actual_days = set(local_days or ["2026-09-02"])
        self.local_days = list(local_days or ["2026-09-02"])

    def missing_market_dates(self, start, end):
        return [d for d in self.local_days if start <= d <= end and d not in self.actual_days]

    def get_latest_market_date(self):
        return self.latest

    def list_trade_dates(self, start_date=None, end_date=None):
        out = list(self.local_days)
        if start_date:
            out = [d for d in out if d >= str(start_date)]
        if end_date:
            out = [d for d in out if d <= str(end_date)]
        return out

    def get_calendar_range(self):
        if not self.local_days:
            return None, None
        return min(self.local_days), max(self.local_days)

    def upsert_trade_calendar(self, days):
        self.local_days = sorted(set(self.local_days) | set(days))
        return len(days)


class _Pro:
    def __init__(self, days):
        self.days = list(days)

    def trade_cal(self, exchange="SSE", start_date=None, end_date=None, is_open="1"):
        del exchange, is_open
        start = str(start_date or "")
        end = str(end_date or "99999999")
        kept = [d for d in self.days if start <= str(d) <= end]
        return pd.DataFrame({"cal_date": kept})


def _updater(*, pro=None, latest="2026-09-02", local_days=None):
    updater = StockDataUpdater.__new__(StockDataUpdater)
    updater.storage = _Store(latest, local_days)
    updater.pro = pro
    updater.dataset_config = {
        "daily": {"data_source": "Tushare", "data_type": "daily", "fields": ["close"]}
    }
    updater.data_fetcher = type("P", (), {"data_source_classes": {}})()
    updater.data_processor = type("P", (), {})()
    updater.first_date_str = "20050101"
    return updater


def test_trade_days_uses_remote_calendar_after_local_end():
    updater = _updater(pro=_Pro(["20260902", "20260903"]))
    assert updater._trade_days("20260903", "20260903") == ["2026-09-03"]


def test_trade_days_sorts_newest_first_calendar_ascending():
    updater = _updater(pro=_Pro(["20260904", "20260903", "20260902"]))
    assert updater._trade_days("20260902", "20260904") == [
        "2026-09-02",
        "2026-09-03",
        "2026-09-04",
    ]


def test_trade_days_empty_remote_window_is_ok():
    updater = _updater(pro=_Pro([]))
    assert updater._trade_days("20260905", "20260906") == []


def test_trade_days_without_pro_refuses_truncated_local():
    updater = _updater(pro=None, local_days=["2026-09-03"])
    with pytest.raises(RuntimeError, match="覆盖不到"):
        updater._trade_days("20260903", "20260904")


def test_update_fails_when_expected_session_writes_zero():
    updater = _updater(pro=_Pro(["20260903"]))
    updater.update_all_stock_by_trade_day = lambda ymd: 0
    assert updater.update_market_data(end_date="20260903") is False


def test_update_succeeds_when_already_current():
    updater = _updater(
        pro=_Pro(["20260903"]),
        latest="2026-09-03",
        local_days=["2026-09-03"],
    )
    assert updater.update_market_data(end_date="20260903") is True


def test_range_window_zero_rows_fails_if_sessions_exist():
    updater = _updater(pro=_Pro(["20260903"]))
    updater._market_uses_range_window = lambda: True
    updater._upsert_range = lambda start, end: 0
    assert updater.update_market_data(end_date="20260903") is False


def test_update_backfills_calendar_holes_before_latest():
    updater = _updater(
        pro=_Pro(["20260901", "20260902", "20260903", "20260904"]),
        latest="2026-09-04",
        local_days=["2026-08-31", "2026-09-03", "2026-09-04"],
    )
    written = []
    updater.update_all_stock_by_trade_day = lambda ymd: written.append(ymd) or 1
    assert updater.update_market_data(end_date="20260904") is True
    assert written == ["20260901", "20260902"]


def test_rebuild_fails_when_expected_session_writes_zero():
    updater = _updater(pro=_Pro(["20260903"]), latest=None)
    updater.first_date_str = "20260903"
    updater.update_all_stock_by_trade_day = lambda ymd: 0
    assert updater.rebuild_market_data(end_date="20260903") is False


def test_rebuild_writes_trade_days_ascending():
    updater = _updater(
        pro=_Pro(["20260904", "20260903", "20260902"]),
        latest=None,
    )
    updater.first_date_str = "20260902"
    written = []
    updater.update_all_stock_by_trade_day = lambda ymd: written.append(ymd) or 1
    assert updater.rebuild_market_data(end_date="20260904") is True
    assert written == ["20260902", "20260903", "20260904"]


def test_closed_calendar_revision_and_missing_prices_are_independent(tmp_path):
    from DailyUpdates.storage import SQLiteStorage

    store = SQLiteStorage(str(tmp_path / "test.db"))
    store.upsert_market_data(pd.DataFrame({
        "ts_code": ["SZ000001", "index_SH000300", "SZ000001", "SZ000001"],
        "trade_date": ["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"],
        "close": [10.0, 4000.0, None, 11.0],
    }))
    store.upsert_trade_calendar(["2020-01-04", "2020-01-07"])
    calls = []

    class Calendar:
        def trade_cal(self, **params):
            calls.append(params)
            return pd.DataFrame({"cal_date": ["20200102", "20200103", "20200104", "20200106", "20200107"],
                                 "is_open": [1, 1, 0, 1, 1]})

    u = _updater(pro=Calendar())
    u.storage = store
    wrote = []
    u.update_all_stock_by_trade_day = lambda day: wrote.append(day) or 1
    assert u.update_market_data("20200106")
    assert wrote == ["20200103"]
    assert len(calls) == 1
    assert store.list_trade_dates(include_future=True) == ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]


def test_retry_exhaustion_continues_and_names_date(monkeypatch):
    from DailyUpdates.data_fetcher.data_fetcher import MarketDayUnavailable
    from loguru import logger
    messages = []
    u = _updater()
    wrote = []
    def write(day):
        if day == "20200102":
            raise MarketDayUnavailable("temporary outage")
        wrote.append(day)
        return 1

    u.update_all_stock_by_trade_day = write
    sink = logger.add(messages.append, format="{message}")
    try:
        assert not u._write_trade_days(["2020-01-02", "2020-01-03"])
    finally:
        logger.remove(sink)
    assert wrote == ["20200103"]
    assert "2020-01-02" in messages[-1]


def test_official_price_wins_and_migration_is_idempotent(tmp_path):
    from DailyUpdates.data_fetcher.data_processor import DataProcessor
    from DailyUpdates.storage import SQLiteStorage

    keys = {"ts_code": ["600182.SH", "600001.SH"], "trade_date": ["20191025"] * 2}
    daily = pd.DataFrame(dict(keys, pre_close=[10., 10.], close=[10., 10.]))
    limits = pd.DataFrame(dict(keys, up_limit=[10.5, None], down_limit=[9.5, None]))
    for raw in ({"daily": daily, "stk_limit": limits}, {"stk_limit": limits, "daily": daily}):
        config = {k: {"fields": list(v.columns)} for k, v in raw.items()}
        panel = DataProcessor().build_panel(raw, config, "20191025", set(), set()).set_index("symbol")
        assert panel.loc["SH600182", "up_limit"] == 10.5
        assert panel.loc["SH600182", "down_limit"] == 9.5
        assert panel.loc["SH600001", "up_limit"] == 11
        assert not any(k.endswith("_stk_limit") for k in panel.columns)
    store = SQLiteStorage(str(tmp_path / "test.db"))
    store.upsert_market_data(daily.assign(up_limit=11., down_limit=9.,
                                          up_limit_stk_limit=[10.5, None], down_limit_stk_limit=[9.5, None]))
    seq = store.get_projection_change_seq()
    assert store.repair_official_limits() == 1
    assert store.repair_official_limits() == 0
    assert store.get_projection_change_seq() == seq + 1
    with store._connect() as db:
        assert sorted(tuple(x) for x in db.execute("SELECT up_limit, down_limit, close FROM market_data")) == [
            (10.5, 9.5, 10.), (11., 9., 10.)]


def test_initial_checkpoint_skips_completed_sidecars_and_keeps_start(monkeypatch, tmp_path):
    from DailyUpdates.data_fetcher.unified_scheduler import UnifiedScheduler

    calls = []
    s = UnifiedScheduler(str(tmp_path / "db.sqlite"))
    config = {"daily": {"data_type": "daily", "fields": ["close"], "token": "private-test-token"},
              "basic": {"data_type": "stock_info"}, "income": {"data_type": "financial"}}

    class FakeUpdater:
        def __init__(self, *args, **kw):
            pass

        def update_all(self, end_date, start_date=None):
            calls.append(start_date)
            s.storage.upsert_market_data(pd.DataFrame({
                "symbol": ["SZ000001"], "trade_date": ["2020-01-03"], "close": [10.],
            }))
            return len(calls) > 1

        def install_new_dataset(self, name, config, **kw):
            calls.append(name)
            return name != "income" or calls.count(name) > 1

    monkeypatch.setattr("DailyUpdates.data_fetcher.unified_scheduler.StockDataUpdater", FakeUpdater)
    assert not s.execute_schedule(config, "20200103", start_date="20200102")["success"]
    assert not s.execute_schedule(config, "20200103")["success"]
    assert not s.config_snapshot_path.exists()
    assert "private-test-token" not in s.pending_path.read_text()
    assert s.execute_schedule(config, "20200103")["success"]
    assert calls == ["20200102", "20200102", "basic", "income", "20200102", "income"]
    assert not s.pending_path.exists()
    assert "private-test-token" not in s.config_snapshot_path.read_text()


def test_existing_failed_setup_can_be_adopted_without_reinstalling_market(tmp_path):
    from DailyUpdates.data_fetcher.unified_scheduler import UnifiedScheduler

    scheduler = UnifiedScheduler(str(tmp_path / "test.db"))
    scheduler.storage.upsert_market_data(pd.DataFrame({
        "symbol": ["SZ000001"], "trade_date": ["2020-01-02"], "close": [10.],
    }))
    cfg = {"daily": {"fields": ["close"]}, "basic": {"data_type": "stock_info"}}
    with pytest.raises(ValueError, match="不匹配"):
        scheduler.resume_initialization({"daily": {"fields": ["missing"]}})
    scheduler.resume_initialization(cfg)
    assert list(scheduler.analyze_config(cfg)["install_dataset_config"]) == ["basic"]
    assert scheduler._initial_progress(cfg, "20050101")["start"] == "2020-01-02"
    with pytest.raises(ValueError, match="配置发生变化"):
        scheduler._initial_progress({"daily": {"fields": ["high"]}}, "20050101")
