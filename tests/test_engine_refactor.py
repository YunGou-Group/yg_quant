"""Small deterministic research-to-ledger acceptance cases. No local data required."""
import json
import sys
from functools import partial
from threading import Lock

import numpy as np
import pandas as pd
import pytest

from DailyUpdates.factor_updates.factors._shared_panel import events_to_wide
from DailyUpdates.storage.bin_storage import BinStorage
from DataStore.financial_pit import ttm_events
from DataStore.returns import training_window, price_return
from FactorEvaluates.return_calculator import ReturnCalculator
from FactorPreprocess import Pipeline, cs
from Strategies.topk import FactorTopK
from StrategyEngine import run_backtest
from StrategyEngine.attribution import evaluate, ledger
from StrategyEngine.backtest.engine import Engine
from StrategyEngine.backtest.panel import PanelStore
from StrategyEngine.holdings import TargetHoldings


DAYS = pd.bdate_range("2024-05-06", periods=6).strftime("%Y-%m-%d").tolist()


def test_pit_restatement_preserves_prefix_and_updates_latest_ttm():
    rows = pd.DataFrame([
        ("A", "20230425", "20230331", 10),
        ("A", "20240506", "20240331", 30),
        ("A", "20240506", "20231231", 100),
        ("A", "20240508", "20230331", 20),
    ], columns=["ts_code", "ann_date", "end_date", "x"])

    def wide(frame):
        return events_to_wide(ttm_events(frame, "x"), pd.Index(DAYS), pd.Index(["A"]))

    old, new = wide(rows.iloc[:-1]), wide(rows)
    pd.testing.assert_frame_equal(old.iloc[:3], new.iloc[:3])
    np.testing.assert_allclose(new.A, [np.nan, 120, 120, 110, 110, 110])
    assert wide(rows.iloc[::-1]).equals(new)


def test_optional_preprocessing_excludes_out_of_pool():
    x = np.array([1., 3., np.nan, 99.])
    mask = np.array([1, 1, 1, 0], dtype=bool)
    pipe = Pipeline(partial(cs.fill, method="median"), cs.zscore)
    assert cs.coverage(x, mask) == pytest.approx(2 / 3)
    np.testing.assert_allclose(pipe(x, mask), [-np.sqrt(1.5), np.sqrt(1.5), 0, np.nan])
    assert np.isnan(x[2])
    out = cs.fill(x, mask, method="industry_median", industry=["x", "y", "x", "x"])
    np.testing.assert_allclose(out, [1, 3, 1, np.nan])
    np.testing.assert_allclose(cs.rank_pct([1, 1, 2]), [.5, .5, 1])
    np.testing.assert_allclose(cs.residualize([1, 3, 5], exposures=[0, 1, 2]), 0, atol=1e-10)


def test_successful_empty_batch_has_its_own_watermark(tmp_path):
    store = BinStorage(str(tmp_path))
    data = pd.DataFrame({"ts_code": ["SZ000001"], "factor_value": [2.], "trade_date": [DAYS[0]]})
    store.upsert_factor_data("f", data, processed_through=DAYS[0])
    store.upsert_factor_data("f", data.iloc[:0], processed_through=DAYS[1])
    info = store.factor_info("f")
    assert info["status"] == "no_values"
    assert info["processed_through"] == DAYS[1]
    assert info["last_valid_date"] == DAYS[0]
    np.testing.assert_allclose(store.read_factor_panel("f").iloc[:, 0], [2, np.nan])


def test_mature_labels_align_with_evaluator_and_raw_fill_price():
    px = np.array([[8., 3.], [10., 3.], [5., 6.], [6., 4.], [99., 8.]])
    adj = np.array([[1., 1.], [1., 1.], [2., 1.], [2., 1.], [2., 1.]])
    store = PanelStore.from_arrays(DAYS[:5], ["A", "B"], open=px, close=px + 1,
                                   extra_market={"adj_factor": adj})
    ctx = store.day_context(3, position=np.zeros(2), cash=1, value=1, execute_on=DAYS[4])
    length, entries = training_window(ctx, 2, 1)
    assert length == 4
    expected = ReturnCalculator(pd.DataFrame(px * adj, index=DAYS[:5])).get(1)
    np.testing.assert_allclose(price_return(entries[:-1], entries[1:]), expected.iloc[:2])
    np.testing.assert_allclose(ctx.history("close", 2, columns=[0])[:, 0], [12, 14])
    np.testing.assert_allclose(ctx.history("open", 2, adjust="none")[:, 0], [5, 6])
    assert ctx.market("open")[0] == 6
    assert training_window(ctx, 2, 1, refit=False) == (1, None)


def _panel():
    return PanelStore.from_arrays(
        DAYS, ["A"], open=np.array([[10], [10], [np.nan], [6], [8], [9]]),
        close=np.array([[10], [11], [np.nan], [6.5], [8], [9]]),
        dividends={DAYS[2]: (np.array([0]), np.array([1.]), np.array([2.]))},
        delist_on=[DAYS[4]], mask=np.ones((6, 1), bool),
        factors={"f": np.array([[1], [np.nan], [np.nan], [1], [1], [1]])},
    )


@pytest.mark.parametrize("mode, final", [("zero", 195.), ("last_price", 1389.4)])
def test_dividend_halt_and_delist_reconcile(mode, final):
    result = Engine(_panel(), initial_cash=1100, slippage=0, delist_mode=mode).run(FactorTopK("f"))
    np.testing.assert_allclose(result.nav, [1100, 1195, 1195, 1495, final, final])
    assert result.open_nav[1] == 1095
    assert result.events.event.tolist() == ["buy", "dividend", "stock_dividend", "delist"]
    assert result.skips[0] == {"date": DAYS[1], "reason": "no_valid_factor"}
    eq = result.equity().rename_axis("date").reset_index()
    positions, marks, income = ledger.snapshot_book(eq, result.positions, result.events, 1100)
    assert positions[DAYS[2]]["A"] == 200
    assert income[DAYS[2], "A"] == 600
    assert positions[DAYS[4]] == {}
    sides = ledger.industry_sides(DAYS, ledger.previous_positions(DAYS, positions), marks,
                                  dict(zip(DAYS, result.cash)), {}, income=income)
    port = {row["period"]: row["return"] for row in sides["portfolio"]
            if row["industry"] != ledger.CASH_BUCKET}
    assert port[DAYS[2]] == pytest.approx(0.)
    assert port[DAYS[4]] == pytest.approx((final - 195) / 1300 - 1)
    returns = ledger.period_returns(DAYS, dict(zip(DAYS, result.cash)), positions, marks, initial_cash=1100)
    assert np.prod([1 + r["portfolio_return"] for r in returns]) == pytest.approx(final / 1100)
    with pytest.raises(ValueError, match="不一致"):
        ledger.snapshot_book(eq, result.positions, result.events.iloc[:-1], 1100)


def test_hold_resume_and_explicit_flat_charge_minimum_then_tax():
    px = np.full((6, 2), 10.)
    store = PanelStore.from_arrays(DAYS, ["A", "B"], open=px, close=px,
        factors={"f": [[1, np.nan], [np.nan, np.nan], [np.nan, 2], [1, 0], [1, 1], [1, 1]]})

    class TestStrategy(FactorTopK):
        def score(self, ctx):
            return TargetHoldings.flat(ctx) if ctx._t >= 3 else super().score(ctx)

    result = Engine(store, initial_cash=1100, slippage=0).run(TestStrategy("f", n=1))
    assert result.positions.symbol.tolist() == ["A", "A", "B"]
    events = result.events
    np.testing.assert_allclose(events.commission, [5, 5, 5, 5])
    np.testing.assert_allclose(events.tax, [0, .5, 0, .5])
    assert result.cash[-1] == 1079


@pytest.mark.parametrize("suffix,mode", [("csv", "zero"), ("parquet", "last_price")])
def test_saved_run_and_attribution(tmp_path, monkeypatch, suffix, mode):
    monkeypatch.setattr(PanelStore, "load", lambda **kw: _panel())
    options = dict(strategy="topk", factors=["f"], delist_mode=mode, no_benchmark=True, cash=1100, slippage=0)
    run = run_backtest(**options, out=str(tmp_path / ("run." + suffix)), result_mode="full")
    assert run.metrics["nav_end"] == pytest.approx(195 if mode == "zero" else 1389.4)
    assert pd.read_parquet(run["files"]["targets"]).action.iloc[1] == "hold"
    assert run_backtest(**options, save=False, result_mode="metrics").metrics == run.metrics
    monkeypatch.setattr(evaluate, "SQLiteStorage", lambda path: None)
    monkeypatch.setattr(evaluate, "_load_prices", lambda *a, **kw: pytest.fail("完整账本不应回读行情"))
    monkeypatch.setattr(evaluate, "_industry_payload", lambda *a, **kw: ({}, ""))
    monkeypatch.setattr(evaluate, "build_factor_payload", lambda *a, **kw: ({}, ""))
    report = evaluate.attribute_snapshot(run["files"]["snapshot"])
    assert report["valuation"] == "close"
    assert report["benchmark"] is None
    totals = report["attribution"]["pnl"]["totals"]
    assert totals["fees"] == pytest.approx(run.metrics["fee_total"])
    assert totals["total_mtm"] == pytest.approx(run.metrics["nav_end"] - 1100)


def test_entrypoints_match(monkeypatch, tmp_path):
    from App.routers.backtest import BacktestRequest, _run_job
    from StrategyEngine import __main__ as cli

    monkeypatch.setattr(PanelStore, "load", lambda **kw: _panel())
    options = dict(strategy="topk", factor="f", no_benchmark=True, cash=1100, slippage=0)
    direct = run_backtest(**options, save=False)
    out = tmp_path / "cli.parquet"
    monkeypatch.setattr(sys, "argv", ["strategy", "--mode", "backtest", "--strategy", "topk",
                        "--factor", "f", "--no-benchmark", "--cash", "1100", "--slippage", "0",
                        "--out", str(out)])
    monkeypatch.setattr(cli.logging, "basicConfig", lambda **kw: None)
    cli.main()
    command = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))

    class State:
        backtest_lock = Lock()

        def set_job(self, job, **kwargs):
            self.__dict__.update(kwargs)

    state = State()
    body = BacktestRequest(**options, save=False)
    _run_job(state, "job", body.model_dump() if hasattr(body, "model_dump") else body.dict())
    assert state.status == "done", state.error
    for key in ("params", "equity", "metrics", "skips"):
        assert command[key] == state.result[key] == direct[key]

def test_osap_late_peer_and_restatement_do_not_change_earlier_scores():
    from DailyUpdates.factor_updates.factors.osap._acct import signal_frame
    from DailyUpdates.factor_updates.factors.osap._statements import prepare_panel

    income = pd.DataFrame([
        ("A", "20231231", DAYS[0], 100., 60.),
        ("B", "20231231", DAYS[1], 300., 200.),
        ("A", "20231231", DAYS[2], 300., 120.),
    ], columns=["ts_code", "end_date", "ann_date", "revenue", "oper_cost"])
    balance = income.iloc[:2, :3].assign(total_assets=100.)
    members = pd.DataFrame({"ts_code": ["A", "B"], "industry": "X", "in_date": "2020-01-01"})

    def signals(n):
        panel = prepare_panel({"income": income.iloc[:n], "balancesheet": balance.iloc[:n]})
        return signal_frame(panel, members).sort_values("ann_date").reset_index(drop=True)

    early, all_rows = signals(1), signals(3)
    np.testing.assert_allclose(all_rows.herf, [1., .625, .5])
    np.testing.assert_allclose(all_rows.gp, [.4, 1., 1.8])
    assert early.herf[0] == all_rows.herf[0]
    assert early.gp[0] == all_rows.gp[0]

def test_small_cap_uses_next_day_and_latest_period():
    from Strategies.small_cap import _index_financial, _latest_fin
    rows = pd.DataFrame({"symbol": "A", "ann_date": DAYS[:3],
                         "end_date": [20240331, 20231231, 20240331],
                         "roe": [3., 2., 4.], "roa": 1.})
    versions = _index_financial(rows)["A"]
    assert _latest_fin(versions, DAYS[0]) is None
    assert _latest_fin(versions, DAYS[2]).roe == 3.
    assert _latest_fin(versions, DAYS[3]).roe == 4.

def test_cached_lgbm_only_reads_one_day(monkeypatch):
    from Strategies import lgbm

    px = np.arange(1., 65.)[:, None]
    store = PanelStore.from_arrays(
        pd.bdate_range("2023-01-01", periods=64).strftime("%Y-%m-%d"), ["A"],
        open=px, close=px + 100, extra_market={"adj_factor": np.full_like(px, 2.)},
        factors={"f": px * 10},
    )
    model = object()
    calls = []

    def combine(hist, signs, entries, mask, **kwargs):
        calls.append((hist[0], entries, mask, kwargs["model"]))
        return hist[0][-1], model

    monkeypatch.setattr(lgbm, "combine_scores_lgbm", combine)
    strat = lgbm.LgbmWeightedTopK(["f"], lookback=60, horizon=2, refit=10, rebalance="daily")
    for t in (62, 63):
        strat.score(store.day_context(t, position=np.zeros(1), cash=1, value=1, execute_on=None))
    features, prices, _, initial = calls[0]
    assert initial is None and features.shape == (63, 1)
    np.testing.assert_array_equal(prices, 2 * px[1:63])
    assert calls[1][0].shape == calls[1][2].shape == (1, 1)
    assert calls[1][1] is None and calls[1][3] is model


def test_revision_of_prior_year_only_affects_yoy_after_disclosure():
    from DailyUpdates.factor_updates.factors.jq._fin import FinEngine

    market = pd.DataFrame({"trade_date": DAYS, "ts_code": "A", "close": 1.})
    fin = pd.DataFrame({"ts_code": "A", "ann_date": ["20230401", DAYS[0], DAYS[2]],
                        "end_date": ["20221231", "20231231", "20221231"],
                        "revenue_ps": [10., 20., 16.], "roe": [1., 1.5, 30.]})
    full = FinEngine(market, financial=fin)
    earlier = FinEngine(market, financial=fin.iloc[:2])
    np.testing.assert_allclose(full._yoy_wide("revenue_ps").A, [np.nan, 1., 1., .25, .25, .25])
    pd.testing.assert_frame_equal(full.pit("roe"), earlier.pit("roe"))
    assert full.pit("roe").A.iloc[-1] == .015
