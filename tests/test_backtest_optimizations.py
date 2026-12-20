"""Regression tests for causal labels, execution, panel reuse and report access."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Strategies import lgbm_barra as barra
from Strategies._rank_sampling import RankOptions
from Strategies.topk import FactorTopK
from StrategyEngine import BacktestDataset, Engine, OpenFillExecutor, PanelStore, run_backtest
from StrategyEngine.attribution import evaluate, ledger, report_store
from StrategyEngine.backtest import dataset, panel
from StrategyEngine.backtest.cursor import VisiblePanel


def _panel():
    prices = np.array([[10.], [10.], [5.], [10.]])
    dates = pd.date_range("2024-01-02", periods=4).strftime("%Y-%m-%d").tolist()
    return PanelStore.from_arrays(dates, ["A"], open=prices, close=prices,
                                  factors={"f": np.ones_like(prices)},
                                  mask=np.ones_like(prices, dtype=bool))


def test_split_and_consolidation_preserve_value_and_reconcile():
    store = _panel()
    close = store.market["close"]
    steps = panel._etf_share_steps(close, close)
    np.testing.assert_allclose(steps[:, 0], [1, 1, 2, .5])
    store.splits = {store.dates[i]: (np.array([0]), steps[i]) for i in (2, 3)}
    result = Engine(store, initial_cash=1000., slippage=0, commission=0,
                    min_commission=0).run(FactorTopK("f"))
    np.testing.assert_allclose(result.nav, 1000.)
    assert list(result.positions.shares) == [100, 200, 100]
    assert list(result.events.event) == ["buy", "etf_split", "etf_split"]
    positions, marks, income = ledger.snapshot_book(
        result.equity().rename_axis("date").reset_index(), result.positions, result.events, 1000.)
    held = ledger.previous_positions(store.dates, positions)
    rows = ledger.holding_rows(store.dates, held, marks, income)
    assert len(rows) == 2
    for row in rows:
        assert row["start_price"] == row["end_price"]


def test_slipped_fill_respects_valid_bands_only():
    broker = OpenFillExecutor(slippage=.01)
    px = np.array([13.53, 10., 10.])
    np.testing.assert_allclose(broker.fill_price(px, sell=False, limit=[13.54, np.nan, 0]),
                               [13.54, 10.1, 10.1])
    np.testing.assert_allclose(broker.fill_price(px, sell=True, limit=[13.52, np.nan, 0]),
                               [13.52, 9.9, 9.9])


def test_rank_sample_after_full_grading():
    x = np.arange(2000., dtype=float)[None, :]
    mask = np.ones_like(x, dtype=bool)

    def stack(**kw):
        return barra.stack_barra_xy([x], [1], x, mask, lookback=1, horizon=4, **kw)

    _, grades, groups = stack()
    assert groups.tolist() == [2000]
    np.testing.assert_array_equal(np.bincount(grades), [400] * 5)
    a = stack(group_cap=505, sampling="stratified")
    b = stack(group_cap=505, sampling="stratified")
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(np.bincount(a[1]), [101] * 5)
    _, tail, _ = stack(group_cap=512, sampling="tails")
    assert set(tail) == {0, 4}
    assert RankOptions().limit == 0 and RankOptions().jobs == 4
    with pytest.raises(ValueError):
        RankOptions(sampling="unknown")


@pytest.fixture
def style_store(monkeypatch):
    rng = np.random.default_rng(7)
    size = (42, 100)
    dates = pd.bdate_range("2023-02-01", periods=size[0]).strftime("%Y-%m-%d").tolist()
    symbols = [f"s{i}" for i in range(size[1])]
    members = pd.DataFrame(dict(symbol=symbols, industry_code=[f"I{i%3}" for i in range(size[1])],
                                in_date=dates[0], out_date=None))
    members.loc[0, "out_date"] = dates[12]
    members.loc[len(members)] = [symbols[0], "I4", dates[12], None]
    members["industry_name"] = members.industry_code
    monkeypatch.setattr(barra, "MarketPanelLoader", lambda: SimpleNamespace(storage=None))
    monkeypatch.setattr("FactorEvaluates.industry_panel._read_members", lambda *a, **kw: members.copy())
    mask = rng.random(size) > .05
    raw = {name: rng.normal(size=size) for name in barra.RAW_STYLE_NAMES}
    raw["style_size"] += 10
    raw["alpha"] = rng.normal(size=size).astype("f4")
    adj = np.ones(size)
    adj[11:, 2:6] = 2.
    px = rng.uniform(19., 20., size=size) / adj
    store = PanelStore.from_arrays(dates, symbols, open=px, close=px, mask=mask,
                                    factors=raw, extra_market={"adj_factor": adj})
    return store


@pytest.mark.parametrize("label", ["raw", "resid", "style", "util", "sharpe"])
def test_incremental_book_matches_all_labels(style_store, label):
    ref = barra._build_book(style_store, 8, 20, label, 2.)
    view = VisiblePanel(style_store)
    holder = SimpleNamespace(harvest=0, pos_style=False)
    for t in (19, 31, 35, 41):
        view.reveal(t + 1)
        book = barra.barra_book(view, 8, 20, label, 2., through=t, owner=holder)
    np.testing.assert_allclose(book.label, ref.label, atol=1e-10)
    if label in ("resid", "raw"):
        assert holder._barra_cursor.daily is None


def test_specific_labels_match_dense_regression_and_stop_at_maturity(style_store):
    store = style_store
    size, raw, mask = store.mask.shape, store.factors, store.mask
    horizon, lookback = 8, 24
    ref = barra._build_book(store, horizon, 20, "resid", 2.)
    view = VisiblePanel(store)
    cache = barra.SpecificLabels(view)
    for t in (32, 34, 41):
        view.reveal(t + 1)
        label = cache.window(view, t, lookback, horizon)
        start = t - horizon - lookback
        chosen = np.arange(lookback - 1, -1, -2)
        assert max(cache.rows) == t - horizon - 1
        assert min(cache.rows) >= start
        assert np.isfinite(label).sum() > 900
        np.testing.assert_allclose(label[chosen], ref.label[start + chosen], atol=1e-11)
        assert np.isnan(label[lookback:]).all()
        book = barra.barra_book(view, horizon, 20, "resid", 2., through=t)
        residual = barra.residual_factor_panel(view, book, "alpha")
        assert residual.shape == (t + 1, size[1])
    np.testing.assert_allclose(book.harvest, ref.harvest, atol=1e-10)
    dense = barra._residualize_panel(raw["alpha"], ref.xt, ref.weights, mask, 40, ref.style_k)
    np.testing.assert_allclose(residual, dense, atol=1e-11)


def test_dataset_reuses_only_matched_inputs_and_independent_runs(monkeypatch):
    calls = []
    version = [0]

    def load(**kw):
        calls.append(kw)
        return _panel()

    monkeypatch.setattr(PanelStore, "load", load)
    monkeypatch.setattr(dataset, "_version", lambda factors: version[0])
    shared = BacktestDataset()
    params = dict(strategy="topk", factor="f", no_benchmark=True, save=False, dataset=shared)
    a = run_backtest(**params, cash=1100.)
    b = run_backtest(**params, cash=2200.)
    assert len(calls) == 1
    assert b.metrics["nav_end"] > a.metrics["nav_end"]
    with pytest.raises(ValueError):
        shared._panel.market["open"][0] = 0
    version[0] += 1
    run_backtest(**params)
    run_backtest(**params, start="2024-01-02")
    shared.clear()
    run_backtest(**params, start="2024-01-02")
    assert len(calls) == 4


def test_web_index_avoids_full_load_and_handles_legacy_and_replaced_reports(tmp_path, monkeypatch):
    snap = tmp_path / "run.json"
    snap.write_text("{}")
    dest = report_store.attribution_path(snap)
    report = {"run_id": "sample", "attribution": {"sections": {"industry": {}, "factor": {}}}}
    report_store.save_report(dest, report, evaluate.web_view)
    with monkeypatch.context() as patch:
        patch.setattr(report_store, "_legacy_status", lambda *a: pytest.fail("parsed full JSON"))
        patch.setattr(evaluate, "load_attribution_report", lambda *a: pytest.fail("parsed full JSON"))
        assert report_store.has_attribution(snap)
        assert evaluate.load_attribution_view(str(snap)) == evaluate.web_view(report)
    dest.with_suffix(".json.view").unlink()
    assert report_store.has_attribution(snap)
    assert evaluate.load_attribution_view(str(snap)) == evaluate.web_view(report)
    report_store.save_report(dest, report, evaluate.web_view)
    dest.write_text("{}")
    assert not report_store.has_attribution(snap)
    with pytest.raises(ValueError):
        evaluate.load_attribution_view(str(snap))


@pytest.mark.parametrize("name", ["lgbm", "lgbm_barra", "lgbm_sn", "lgbm_tc", "lgbm_snp", "lgbm_index_enhance"])
def test_ranking_options_reach_strategy_and_snapshot(name, monkeypatch):
    from StrategyEngine.run import args_from_payload, build, _run_params
    monkeypatch.setattr(PanelStore, "load", lambda **kw: _panel())
    args = args_from_payload(dict(strategy=name, factor="f", universe="zz1000", no_benchmark=True,
                                  rank_sampling="stratified", group_cap=125, n_jobs=2))
    _, strategy, _ = build(args)
    assert strategy.rank_options == RankOptions("stratified", 125, 2)
    assert _run_params(args)["rank_sampling"] == "stratified"


def test_compact_universe_keeps_post_exit_quotes_and_seals_lazy_fields(monkeypatch):
    dates = pd.date_range("2024-01-02", periods=3)
    price = pd.DataFrame([[10., 20., 30.], [11., 21., 31.], [12., 22., 32.]],
                         columns=["A", "B", "C"], index=dates)
    def factors(names, **kw):
        assert kw["symbols"] == ["A", "C"]
        return {"f": price[["C", "A"]].astype("f4")}
    loader = SimpleNamespace(storage=None, load_fields=lambda fields, **kw: {k: price for k in fields})
    monkeypatch.setattr(panel, "build_universe_mask", lambda *a: pd.DataFrame(
        [[True, False, False], [False, False, True], [False, False, True]]))
    monkeypatch.setattr(panel, "delist_on", lambda *a: ["", "", ""])
    store = PanelStore.load(compact=True, factors=["f"], market_loader=loader,
                            factor_loader=SimpleNamespace(load_many=factors))
    assert store.symbols == ["A", "C"]
    assert store.market["close"][2, 0] == 12
    view = VisiblePanel(store)
    view.reveal(2)
    assert not view._factor_buf
    assert view.panel_for("f").dtype == np.float32
    assert view.panel_for("f")[1, 0] == 11
    with pytest.raises(IndexError):
        view.panel_for("f")[2]
    assert not view._market_buf
