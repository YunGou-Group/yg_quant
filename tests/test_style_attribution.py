"""Numerical invariants, time alignment and end-to-end panel reuse."""
import numpy as np
import pandas as pd
import pytest

from FactorEvaluates.context import BatchEvalContext, EvalContext
from FactorEvaluates.metrics.attribution_metric import AttributionMetric
from FactorEvaluates.metrics.barra_quantile_metrics import BarraQuantileCorrelationMetric
from FactorEvaluates.batch.batch_eval_runner import BatchEvalRunner
from FactorEvaluates.batch import shared_panel_store
from FactorEvaluates.query import datasets, factors
from RiskModel.exposure import ExposureEngine, RAW_STYLE_NAMES
from RiskModel.regression import Design
from RiskModel.style_returns import StyleReturnEngine
from StrategyEngine.attribution.factors import _attribute_positions
from StrategyEngine.attribution.factor_decomp import factor_attribution
from StrategyEngine.attribution.evaluate import _constituent_weights


def test_industry_only_reference_invariant():
    group = np.repeat([0., 1.], 50)
    for dummy in [group, 1 - group]:
        ctx = BatchEvalContext(
            factors=(group * 2 - 1)[:, None], returns=.02 * group,
            intermediates={"x_t": np.column_stack((np.ones(100), dummy)),
                           "x_names": ["intercept", "ind_other"]})
        out = AttributionMetric().compute_matrix(ctx, {})
        assert out["attr_industry"][0] == pytest.approx(.01)
        assert out["residual"][0] == pytest.approx(0.)
        assert out["attr_error"][0] == pytest.approx(0.)


@pytest.mark.parametrize("weighting", ["equal", "market_cap"])
def test_industry_projection_matches_dense_with_missing_signals(weighting):
    rng = np.random.default_rng(36)
    ids = np.arange(120) % 4
    x = np.column_stack((np.ones(120), rng.normal(size=(120, 3))))
    signals = rng.normal(size=(120, 4))
    signals[ids == 0, 2] = np.nan
    signals[:8, 1] = np.nan
    x[3, 1] = np.nan
    r, cap = rng.normal(size=120), rng.lognormal(size=120)
    dense = np.column_stack((x, np.eye(4)[ids, 1:]))
    design = Design(x, ids, 3)
    b, resid = ExposureEngine.regress_matrix_day(signals, design)
    for j in range(4):
        valid = np.isfinite(signals[:, j]) & design.valid_rows()
        y = signals[valid, j]
        z = (y - y.mean()) / y.std()
        coef = np.linalg.lstsq(dense[valid], z, rcond=None)[0]
        np.testing.assert_allclose(resid[valid, j], z - dense[valid] @ coef, atol=1e-12)
        if j != 2:
            np.testing.assert_allclose(b[:, j], coef, atol=1e-12)
    engine = StyleReturnEngine(weighting=weighting)
    fit = engine.fit_day(design, r, cap)
    ok = design.valid_rows()
    w = np.sqrt(cap[ok]) if weighting == "market_cap" else np.ones(ok.sum())
    expected = np.linalg.lstsq(dense[ok] * w[:, None], r[ok] * w, rcond=None)[0]
    np.testing.assert_allclose(fit.coefficients, expected, atol=1e-12)
    assert not engine.fit_day(Design(np.column_stack((x, x[:, 1]))), r).valid


def panels(n=85, stocks=64):
    rng = np.random.default_rng(28)
    dates = pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    symbols = [f"S{i}" for i in range(stocks)]

    def frame(v):
        return pd.DataFrame(v, index=dates, columns=symbols)
    raw = {key: frame(rng.normal(size=(n, stocks))) for key in RAW_STYLE_NAMES}
    raw["style_beta"].iloc[:, 0] = np.nan
    codes = frame(np.tile(np.arange(stocks) % 3, (n, 1)).astype(str))
    return raw, codes, frame(True), frame(rng.lognormal(1., .05, size=(n, stocks)))


def test_joint_sample_missing_days_and_single_batch_parity():
    raw, codes, mask, prices = panels(5)
    raw["style_beta"].iloc[2] = np.nan
    model = ExposureEngine().build(raw, mask, industry_codes=codes, compact=True)
    signal = prices * 2
    returns = prices / 3 - .9
    metric = AttributionMetric()
    ctx = EvalContext(signal, returns, mask, 1, "test", intermediates={"style_exposures": model})
    result = metric.compute(ctx, {"beta_window": 2})
    assert result.scalars["n_days"] == 4
    assert result.scalars["mean_attr_coverage"] == pytest.approx(4 * 63 / 64 / 5)
    assert pd.isna(result.series["cum_factor"].iloc[2])
    assert pd.isna(result.series["ma_f_style_beta"].iloc[3])
    assert np.isfinite(result.series["factor_return"].iloc[2])
    assert abs(result.series["sample_effect"].iloc[0]) > 1e-8
    np.testing.assert_allclose(result.series["cum_factor"], result.series["cum_explained"]
                               + result.series["cum_residual"] + result.series["cum_sample_effect"])
    for i, design in enumerate(model.designs()):
        batch = BatchEvalContext(signal.values[i, :, None], returns.values[i],
                                 intermediates={"x_t": design, "x_names": ["intercept", *model.names],
                                                "market_weights": model.weights.values[i]})
        out = metric.compute_matrix(batch, {})
        for name, values in out.items():
            np.testing.assert_allclose(result.series[name].iloc[i], values[0], atol=1e-12)


def test_positions_use_lagged_weights_and_uncovered_effect():
    raw, codes, mask, prices = panels(3)
    model = ExposureEngine().build(raw, mask, industry_codes=codes, compact=True)
    prices.iloc[:, 0] = [10., 10.5, 10.]
    a, b, c = prices.index
    payload = _attribute_positions(model, [a, b, c], prices.values, prices.columns,
                                   {b: {"S0": .1}, c: {"S1": .2}}, {a: {"S2": .4}, c: {"S3": .9}})
    assert payload["coverage"][0]["portfolio_coverage"] == 0
    assert payload["coverage"][1]["benchmark_missing"]
    assert payload["uncovered_returns"][0]["contribution"] == pytest.approx(.005)
    assert all(row["period"] == b for row in payload["exposures"])
    table = factor_attribution(payload["exposures"], payload["factor_returns"],
                               payload["specific_returns"], uncovered_returns=payload["uncovered_returns"])
    expected = .005 - .4 * (prices.loc[b, "S2"] / prices.loc[a, "S2"] - 1)
    assert table.contribution.sum() == pytest.approx(expected)


def test_group_rank_with_ties_and_pairwise_nans():
    from FactorEvaluates.matrix_utils import assign_quantiles
    rng = np.random.default_rng(7)
    signal = rng.integers(0, 20, (240, 3)).astype(float)
    style = rng.integers(0, 30, (240, 2)).astype(float)
    style[::5, 0] = np.nan
    signal[::4, 1] = np.nan
    labels = assign_quantiles(signal, 4)
    batch = BatchEvalContext(factors=signal, barra=style)
    out = BarraQuantileCorrelationMetric().compute_matrix(batch, {"n_quantiles": 4})
    for j in range(3):
        for i, name in enumerate(RAW_STYLE_NAMES[:2]):
            for q in range(1, 5):
                rows = (labels[:, j] == q) & np.isfinite(style[:, i])
                x, y = pd.Series(signal[rows, j]), pd.Series(style[rows, i])
                assert out[f"barra_corr_Q{q}_{name}"][j] == pytest.approx(x.rank().corr(y.rank()))


def test_batch_shared_market_roundtrip(tmp_path, monkeypatch):
    raw, codes, mask, prices = panels()
    data = dict(raw, signal=prices, inverse=-prices)

    class Market:
        storage = None
        _field_panels = {}

        def load_open(self):
            return prices.copy()

    class Loader:
        def load_many(self, names, **kwargs):
            return {k: data[k] for k in names}

    monkeypatch.setattr(shared_panel_store, "MarketPanelLoader", Market)
    monkeypatch.setattr(shared_panel_store, "build_universe_mask", lambda *args: mask)
    monkeypatch.setattr(shared_panel_store, "load_l1_code_panel", lambda *args: (codes, {}))
    monkeypatch.setattr(datasets, "runs_root", lambda: tmp_path)
    calls = []
    original = StyleReturnEngine.fit_day

    def track(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StyleReturnEngine, "fit_day", track)
    for workers in (1, 2):
        run = f"sample{workers}"
        calls.clear()
        result = BatchEvalRunner(factor_loader=Loader(), batch_size=1, n_workers=workers).run({
            "run_id": run, "xt_full": True, "factors": ["signal", "inverse"],
            "metrics": ["exposure", "pure_ic", "attribution"], "horizon": 1,
        })
        assert result["meta"]["has_xt"]
        assert len(calls) <= len(prices) + 1  # one optional schema probe
        for key in ["f_style_size", "cum_f_style_size", "ma_f_style_size"]:
            assert pd.read_parquet(tmp_path / run / "daily" / f"{key}.parquet").shape[1] == 1
            assert factors.factor_series("signal", key, run)["values"] == factors.factor_series("inverse", key, run)["values"]
        for key in ("factor_return", "explained", "residual", "attr_industry", "beta_style_size"):
            frame = pd.read_parquet(tmp_path / run / "daily" / f"{key}.parquet")
            assert frame.signal.notna().sum() >= 80
            np.testing.assert_allclose(frame.signal, -frame.inverse, atol=1e-6)
            if workers == 2:
                np.testing.assert_allclose(frame, pd.read_parquet(tmp_path / "sample1" / "daily" / f"{key}.parquet"))


def test_benchmark_seed_and_rebalance_are_asof(tmp_path):
    from DailyUpdates.storage import SQLiteStorage
    from StrategyEngine.attribution.ledger import industry_sides

    store = SQLiteStorage(str(tmp_path / "weights.db"))
    with store._connect() as connection:
        connection.executemany(
            "INSERT INTO index_constituent(index_code,symbol,trade_date,weight) VALUES(?,?,?,?)",
            [("000300.SH", "A", "2026-08-31", 100.), ("000300.SH", "B", "2026-09-30", 100.)],
        )
    dates = ["2026-09-09", "2026-09-30", "2026-10-08"]
    weights = _constituent_weights(store, dates, "000300.SH")
    assert weights == {dates[0]: {"A": 1.}, dates[1]: {"B": 1.}, dates[2]: {"B": 1.}}
    stock_returns = pd.DataFrame({"A": [0., .1, .2], "B": [0., -.3, .4]}, index=dates)
    result = industry_sides(dates, {}, {}, {}, {d: {"A": "甲", "B": "乙"} for d in dates},
                            benchmark_weights=weights, benchmark_returns=stock_returns)
    assert [r["return"] for r in result["benchmark"]] == [.1, .4]


def test_standardized_beta_uses_signal_support():
    raw, codes, mask, prices = panels(3)
    prices.iloc[:, :20] = np.nan
    model = ExposureEngine().build(raw, mask, industry_codes=codes, compact=True)
    adjusted = {}
    _, beta = ExposureEngine().regress(prices, model, standardized=adjusted)
    for i, design in enumerate(model.designs()):
        good = design.valid_rows() & prices.iloc[i].notna().values
        std = design.x[good, 1].std()
        assert adjusted["style_size"].iloc[i] == pytest.approx(beta.style_size.iloc[i] * std)


def test_no_coverage_is_not_a_zero_return():
    raw, codes, mask, prices = panels(3)
    raw["style_size"].iloc[:] = np.nan
    model = ExposureEngine().build(raw, mask, industry_codes=codes, compact=True)
    ctx = EvalContext(prices, prices, mask, 1, "test", intermediates={"style_exposures": model})
    out = AttributionMetric().compute(ctx, {})
    assert out.scalars["n_days"] == 0
    assert np.isnan(out.scalars["cum_explained"])
    assert out.series["cum_factor"].isna().all()
    assert out.series["cum_residual"].isna().all()
    assert out.series["attr_coverage"].eq(0).all()
