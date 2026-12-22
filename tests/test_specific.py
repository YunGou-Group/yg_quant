"""Chronology, portfolio accounting, risk budgets and screening contracts."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from FactorEvaluates.specific_book import diagnostics, initial_screen, passes, redundancy
from RiskModel.specific import RAW_STYLE_NAMES, STYLES, mature_labels, realized_panels
from Strategies.specific import calibration
from StrategyEngine import PanelStore, run_backtest
from StrategyEngine.allocators.specific import Budget, allocate, expected_cost
from StrategyEngine.allocators.trade_gate import buffered_picks, EconomicGate
from StrategyEngine.backtest.specific import contribution, summarize_specific
from StrategyEngine.catalog import by_name, merge_cli_fields
from StrategyEngine.run import args_from_payload, build
import trading_costs


def test_labels_entry_day_and_exit_overnight():
    cc = np.arange(12, dtype=float)[:, None]
    day, night = cc*.4, cc*.6
    for h in (1, 2, 5):
        y = mature_labels(cc, day, night, h)
        expected = [day[t+1]+cc[t+2:t+1+h].sum(axis=0)+night[t+1+h]
                    for t in range(11-h)]
        np.testing.assert_allclose(y, expected)
    cc[4] = np.nan
    invalid = mature_labels(cc, day, night, 3)
    assert np.flatnonzero(np.isnan(invalid[:, 0])).tolist() == [1, 2]


def test_risk_data_prefix_and_exit_open_are_sealed():
    rng = np.random.default_rng(102)
    days = pd.bdate_range("2023-02-01", periods=8).strftime("%Y-%m-%d")
    def frame(x):
        return pd.DataFrame(x, index=days, columns=[str(i) for i in range(90)])
    raw = {name: frame(rng.normal(size=(8, 90))) for name in RAW_STYLE_NAMES}
    mask = frame(np.ones((8, 90), bool))
    industries = frame(np.tile(np.arange(90)%3, (8, 1)))
    opens, closes = rng.uniform(8, 10, size=(2, 8, 90))
    a = realized_panels(raw, mask, industries, opens, closes)
    closes[5:] *= 3.
    industries.iloc[6:] = 5
    b = realized_panels(raw, mask, industries, opens, closes)
    assert np.isfinite(a["specific_cc"][1:]).all()
    for key in a:
        np.testing.assert_allclose(a[key][:5], b[key][:5])
    np.testing.assert_allclose(a["specific_night"][5], b["specific_night"][5])
    for data in (a, b):
        data["y"] = mature_labels(data["specific_cc"], data["specific_day"],
                                  data["specific_night"], 4)
    np.testing.assert_allclose(a["y"][0], b["y"][0])


def test_intraday_fill_signed_and_cost_exact():
    market = dict(open=np.array([[10., 20.]]*2), risk_benchmark=np.array([[.5, .5]]*2),
                  specific_cc=np.array([[.02, -.03]]*2), specific_day=np.array([[.01, -.01]]*2))
    report = SimpleNamespace(filled=np.array([-100., 50.]), price=np.array([9.99, 20.02]), fee=10.)
    row = contribution(market, 1, np.array([1., 0.]), 1000., report, 1.)
    assert row["specific_holding"] == pytest.approx(.025)
    assert row["specific_trade"] == pytest.approx(-.02)
    assert row["specific_slippage"] == pytest.approx(.002)
    assert row["specific_fees"] == pytest.approx(.011)
    assert row["net_specific"] == pytest.approx(-.008)
    row2 = dict(row, specific_gross=np.nan)
    assert summarize_specific(pd.DataFrame([{}, row, row2]))["net_specific"] == pytest.approx(-.021)


def test_risk_allocator_obeys_bounds_or_explicit_hold():
    n = 80
    rng = np.random.default_rng(4)
    market = {"risk_"+k: rng.normal(size=n) for k in STYLES}
    market["risk_benchmark"] = np.full(n, 1/n)
    market["risk_industry"] = np.arange(n)%3
    ctx = SimpleNamespace(position=np.zeros(n), symbols=list(map(str, range(n))),
                          asof="2024-01-01", execute_on=None, value=1e6,
                          market=market.get, universe=lambda: np.ones(n, bool),
                          history=lambda key, lookback: np.full((lookback,n), .01))
    budget = Budget(n=40, max_weight=.05, industry=.02)
    alpha = rng.normal(size=n)*.01
    target = allocate(ctx, alpha, budget, trading_costs.default_costs(), 20)
    assert target.action == "rebalance"
    w = target.aligned(ctx.symbols)
    assert len(target.weights) <= 40 and w.sum() == pytest.approx(1.)
    assert w.max() <= .050001
    diff = w-market["risk_benchmark"]
    assert np.max(np.abs(np.bincount(market["risk_industry"], weights=diff))) <= .020001
    assert abs(diff @ market["risk_style_beta"]) <= .100001
    ctx.position = w
    again = allocate(ctx, -alpha, budget, trading_costs.default_costs(), 20)
    if again.action != "hold":
        assert np.abs(again.aligned(ctx.symbols)-w).sum() <= .700002
    market["risk_benchmark"][:] = 0
    assert allocate(ctx, alpha, budget, trading_costs.default_costs(), 20).action == "hold"


def test_missing_solver_is_not_reported_as_infeasible(monkeypatch):
    monkeypatch.setattr("cvxpy.installed_solvers", lambda: [])
    with pytest.raises(RuntimeError, match="CLARABEL"):
        allocate(None, None, Budget(), trading_costs.default_costs(), 20)


def test_selection_and_calibration():
    values = np.arange(6.)
    pos = np.array([0., 0., .5, 0., 0., .5])
    pick = buffered_picks(values, np.ones(6, bool), pos, 2, 4)
    assert set(pick) == {2, 5}
    scores = np.arange(180.).reshape(3, 60)
    assert calibration(scores, scores*.003) == pytest.approx(.003)
    assert calibration(scores, -scores) == 0
    assert expected_cost(np.array([.01, -.01]), 1e5, **trading_costs.default_costs()) == pytest.approx(.000123)


@pytest.mark.parametrize("name", ["specific_ir", "lgbm_specific", "lgbm_dual"])
def test_registered(name, monkeypatch):
    assert name in by_name()
    merge_cli_fields()
    monkeypatch.setattr(PanelStore, "load", lambda **kw: kw)
    args = args_from_payload(dict(strategy=name, factor="foo,-bar", no_benchmark=True))
    with pytest.raises(ValueError):
        build(args)
    args.benchmark, args.no_benchmark = "index_SH000852", False
    panel, strategy, _ = build(args)
    assert panel["specific_benchmark"] == args.benchmark
    assert strategy.legs == [("foo", 1.), ("bar", -1.)]


def test_screen_freezes_direction_purges_boundary_and_scores_costs():
    dates = pd.bdate_range("2020-01-01", periods=800).strftime("%Y-%m-%d")
    residual = pd.DataFrame({"f": -np.ones(len(dates))}, index=dates)
    residual.iloc[594:] = 5000
    row = initial_screen(residual, residual*0+1, dates[600], 5).loc["f"]
    assert row.candidate and row.direction == -1
    gross = np.tile([.002, -.001], 400)
    frame = pd.DataFrame(dict(specific_gross=gross, specific_cost=.00005, specific_trade=0.,
                              specific_slippage=.00003, specific_coverage=1., turnover=.05), index=dates)
    stats = diagnostics(frame)
    assert passes(stats)
    assert not passes(dict(stats, cost_consumption=.9))
    assert stats["stress_net"] < stats["net_specific"]
    sample = (frame.specific_gross, {"A"}, {"B"})
    pair = redundancy(dict(A=sample, B=sample)).iloc[0]
    assert pair.specific_corr == pytest.approx(1.)
    assert pair.trade_jaccard == 1 and pair.delta_ir == pytest.approx(0.)


def test_live_report_matches_fills_and_web_payload(monkeypatch, tmp_path):
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    px = np.full((3, 2), 10.)
    panel = PanelStore.from_arrays(days, ["A", "B"], open=px, close=px,
                                   factors={"f": np.array([[2., 1.], [1., 2.], [1., 2.]])})
    panel.market.update(specific_cc=np.zeros_like(px),
                        specific_day=np.array([[0., 0.], [.01, 0.], [.01, .02]]),
                        risk_benchmark=np.full_like(px, .5),
                        risk_industry=np.array([[0., 1.]]*3))
    for k in STYLES:
        panel.market["risk_"+k] = np.zeros_like(px)
    monkeypatch.setattr(PanelStore, "load", lambda **kw: panel)
    monkeypatch.setattr("StrategyEngine.run._bind_benchmark", lambda *a: "bench")
    monkeypatch.setattr("StrategyEngine.run.MarketPanelLoader", lambda: SimpleNamespace(
        load_index_close=lambda symbol: pd.Series([1., 1., 1.], index=days)))
    result = run_backtest(strategy="topk", factor="f", n=1, cash=1100, specific_report=True,
                          out=str(tmp_path / "run.parquet"))
    saved = pd.read_parquet(result["files"]["equity"])
    assert saved.specific_trade.iloc[1] == pytest.approx(10/1100)
    assert saved.specific_fees.iloc[1] == pytest.approx(5/1100)
    assert saved.specific_slippage.iloc[1] == pytest.approx(.9/1100)
    assert saved.net_specific.sum() == pytest.approx(result.metrics["net_specific"])
    assert result["equity"]["net_specific"][-1] == pytest.approx(result.metrics["net_specific"])
    assert saved.max_industry_deviation.iloc[1] == pytest.approx(.5)


def test_gate_uses_only_forecasts_that_have_exited():
    rows = np.tile(np.arange(60, dtype=float), (10, 1))
    ctx = SimpleNamespace(position=np.zeros(60), _store=SimpleNamespace(panel_for=lambda k: rows))
    gate = EconomicGate(2, trading_costs.default_costs(), 1)
    for t in range(7):
        ctx._t = t
        assert gate.accept(ctx, rows[t], ctx.position)
        assert len(gate.estimates) == max(0, t-2)


def test_profile_does_not_reselect_missing_future_winners():
    from FactorEvaluates.specific_book import profile
    values = np.arange(100.)[None, :]
    labels = values.copy()
    labels[0, -3:] = np.nan
    out = profile(values, np.ones_like(values, bool), labels, np.full_like(values, .01), 1, 10)
    assert out["top_n_valid"] == 0
    assert out["Q1"] < 0 and np.isnan(out["Q10"])
