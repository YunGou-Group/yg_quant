"""对照旧写入路径，验证文件、元数据以及全量切换增量的边界。"""
import logging

import numpy as np
import pandas as pd
import pytest

from DailyUpdates.factor_updates.cache import PanelCache
from DailyUpdates.factor_updates.factor_updater import FactorUpdater
from DailyUpdates.storage.bin_storage import BinStorage
from DailyUpdates.storage.factor_packing import PackingPlan


DAYS = pd.bdate_range("2024-01-02", periods=70).strftime("%Y-%m-%d").tolist()


@pytest.fixture
def store(tmp_path):
    storage = BinStorage(str(tmp_path))
    storage.write_calendar(DAYS)
    storage.write_instruments({
        "SZ000001": (DAYS[0], ""),
        "SH600000": (DAYS[3], ""),
        "SZ000002": (DAYS[2], ""),
    })
    storage.register_delist("SZ000001", DAYS[65])
    return storage


def assert_same(store, a, b):
    for left, right in zip(store._factor_paths(a), store._factor_paths(b)):
        assert left.read_bytes() == right.read_bytes()
    assert store._meta[a] == store._meta[b]


def test_panel_matches_reference_and_appends(store):
    rng = np.random.default_rng(11)
    panel = pd.DataFrame(
        rng.normal(size=(67, 2)), index=DAYS[:67], columns=["600000.SH", "000001.SZ"]
    )
    panel.iloc[:2] = np.nan
    panel.iloc[7, 0] = -np.inf
    panel.iloc[63, 1] = np.nan
    long = panel.replace([np.inf, -np.inf], np.nan).stack().rename("factor_value").reset_index()
    long.columns = ["trade_date", "ts_code", "factor_value"]
    kwargs = dict(processed_through=DAYS[67], price_adjust="hfq")
    store.upsert_factor_data("old", long, replace=True, **kwargs)
    # 未排序行、缺列、停牌、退市边界以及末尾全空交易日。
    panel.index = pd.to_datetime(panel.index)
    store.write_factor_panel("wide", panel.iloc[::-1], **kwargs)
    assert_same(store, "old", "wide")
    for name in ("old", "wide"):
        store.upsert_factor_data(name, pd.DataFrame({
            "trade_date": [DAYS[68]], "ts_code": ["SH600000"], "factor_value": [3.0],
        }), processed_through=DAYS[68])
    assert_same(store, "old", "wide")


def test_long_duplicates_cross_chunks_and_last_nan(store, monkeypatch):
    monkeypatch.setattr(PackingPlan, "block_rows", 2)
    rows = [
        (DAYS[0], "SZ000001", 1.0), (DAYS[5], "SH600000", 12.0),
        (DAYS[5], "SH600000", 9.0), (DAYS[5], "SH600000", 5.0),
        (DAYS[66], "SZ000001", np.inf), (DAYS[0], "SZ000001", np.nan),
    ]
    data = pd.DataFrame(rows, columns=["trade_date", "ts_code", "factor_value"])
    kwargs = dict(replace=True, processed_through=DAYS[67])
    store.upsert_factor_data("old", data, **kwargs)
    monkeypatch.setattr(store, "_pack_days", lambda *a: pytest.fail("unexpected legacy write"))
    assert store.upsert_factor_data("new", data, align_axis=False, **kwargs) == 1
    assert_same(store, "old", "new")


def test_cache_reuse_and_invalidation(store):
    panel = pd.DataFrame({"SZ000002": [22.]}, index=[DAYS[6]])
    store.write_factor_panel("a", panel, processed_through=DAYS[6])
    plan = store._packing_cache[1]
    store.write_factor_panel("b", panel, processed_through=DAYS[6])
    assert store._packing_cache[1] is plan
    store.register_delist("SZ000002", DAYS[5])
    store.write_factor_panel("c", panel, processed_through=DAYS[6])
    assert store._packing_cache[1] is not plan
    assert store._read_layout("c").n_floats == store._read_layout("b").n_floats - 2
    store.write_factor_panel("d", panel, processed_through=DAYS[7])
    assert store._read_layout("d").n_days == 8


def test_empty_rebuild_and_invalid_axes(store):
    panel = pd.DataFrame({"SZ000001": [1.]}, index=[DAYS[0]])
    store.write_factor_panel("f", panel, processed_through=DAYS[0])
    store.write_factor_panel("g", panel.assign(OLD=np.nan), processed_through=DAYS[0])
    assert_same(store, "f", "g")
    with pytest.raises(ValueError):
        store.write_factor_panel("f", panel.assign(OLD=123.), processed_through=DAYS[0])
    with pytest.raises(ValueError):
        store.write_factor_panel("f", panel.set_axis([DAYS[1]]), processed_through=DAYS[0])
    with pytest.raises(ValueError):
        store.write_factor_panel("f", pd.concat([panel, panel]), processed_through=DAYS[0])
    assert store.read_factor_panel("f").iloc[0, 0] == 1
    assert store.write_factor_panel("f", panel * np.nan, processed_through=DAYS[4]) == 0
    store.upsert_factor_data("old", pd.DataFrame(), processed_through=DAYS[4], replace=True)
    assert_same(store, "old", "f")
    assert store.factor_info("f")["status"] == "no_values"
    assert store.get_factor_latest_date("f") == DAYS[4]


def test_standardization_fallback_and_future_guard(store):
    frame = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": [pd.Timestamp(DAYS[3])],
                          "factor_value": [1.]})
    store.upsert_factor_data("f", frame, replace=True, align_axis=False, processed_through=DAYS[3])
    assert store.read_factor_panel("f").loc[DAYS[3], "SZ000001"] == 1
    with pytest.raises(ValueError):
        store.upsert_factor_data("f", frame, replace=True, align_axis=False, processed_through=DAYS[2])


def test_bounded_cache_evicts_least_recently_used():
    cache = PanelCache(max_bytes=16)
    panel = pd.DataFrame([[1.0]])
    cache["a"] = panel
    cache["b"] = panel
    assert cache.get("a") is panel
    cache["c"] = panel
    assert set(cache) == {"a", "c"}
    cache["large"] = pd.DataFrame(np.ones((3, 3)))
    assert "large" not in cache
    cache.clear()
    assert not cache


def test_updater_limits_panel_to_requested_dates(store, monkeypatch):
    updater = FactorUpdater.__new__(FactorUpdater)
    updater.factor_storage = store
    updater.logger = logging.getLogger("test")
    updater._market_end = DAYS[4]
    updater.rebuild = True
    updater._rebuild_scope = None
    monkeypatch.setenv("YG_QUANT_FACTOR_START_DATE", DAYS[2])

    class PanelFactor:
        def get_name(self):
            return "x"

        def calculate_panel(self, data):
            return pd.DataFrame({"SZ000001": np.arange(7.)}, index=DAYS[:7])

    result = updater._update_factor(PanelFactor(), pd.DataFrame(), DAYS[4], align_axis=False)
    assert result["rows"] == 3
    assert store._meta["x"]["min_date"] == DAYS[2]
    assert store.get_factor_latest_date("x") == DAYS[4]


def test_read_shared_slice_listing_boundaries_and_unpublished_tail(store):
    cols = ["SZ000001", "SH600000", "SZ000002"]
    panel = pd.DataFrame(np.arange(204).reshape(68, 3), index=DAYS[:68], columns=cols)
    for name, scale in (("a", 1), ("b", -1)):
        store.write_factor_panel(name, panel * scale, processed_through=DAYS[67])
    panel = panel.astype("float32").reindex(DAYS)
    panel.loc[DAYS[65]:, "SZ000001"] = np.nan
    panel.loc[:DAYS[2], "SH600000"] = np.nan
    panel.loc[:DAYS[1], "SZ000002"] = np.nan
    for wanted in [None, ["SH600000", "SZ000001"], ["SZ000002"]]:
        windows = store.read_factor_panels(["a", "b"], DAYS[1], DAYS[-1], wanted)
        for name, scale in (("a", 1), ("b", -1)):
            value = windows[name]
            assert set(value) == set(wanted or cols)
            np.testing.assert_equal(value.values, panel.loc[DAYS[1]:, value.columns].values * scale)
    assert store.read_factor_panel("a", DAYS[-1]).isna().all().all()
