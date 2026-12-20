#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""秩单调性与多头贡献：公式、与分层日收益对齐、summary 列名。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from FactorEvaluates.batch.batch_eval_runner import BatchEvalRunner
from FactorEvaluates.batch.batch_result_writer import BatchResultWriter
from FactorEvaluates.context import BatchEvalContext, EvalContext
from FactorEvaluates.metric_discoverer import MetricDiscoverer
from FactorEvaluates.metrics.factor_shape_metric import (
    FactorShapeMetric,
    group_means_and_bench,
    long_contribution_ratio,
    spearman_mono_score,
)
from FactorEvaluates.metrics.quantile_metric import QuantileMetric


def test_mono_score_perfect_flat_and_one_inversion():
    assert spearman_mono_score([1, 2, 3, 4, 5]) == 1.0
    assert spearman_mono_score([5, 4, 3, 2, 1]) == -1.0
    assert abs(spearman_mono_score([1, 2, 4, 3, 5]) - 0.9) < 1e-12
    assert np.isnan(spearman_mono_score([1, 1, 1, 1]))
    assert np.isnan(spearman_mono_score([1, np.nan, 3]))


def test_long_contribution_bands_and_flat_spread():
    assert long_contribution_ratio(0.02, -0.02, 0.0) == 0.5
    assert abs(long_contribution_ratio(0.03, -0.01, 0.0) - 0.75) < 1e-12
    assert abs(long_contribution_ratio(0.002, -0.02, 0.0) - (0.002 / 0.022)) < 1e-12
    assert np.isnan(long_contribution_ratio(0.01, 0.01, 0.0))
    assert np.isnan(long_contribution_ratio(np.nan, -0.01, 0.0))


def test_group_means_match_quantile_metric():
    rng = np.random.RandomState(0)
    factors = rng.randn(50, 2)
    factors[0, 0] = np.nan
    returns = rng.randn(50) * 0.01
    ctx = BatchEvalContext(
        factors=factors,
        returns=returns,
        mask=np.ones(50, dtype=bool),
        n_quantiles=5,
    )
    produced = QuantileMetric().compute_matrix(
        ctx, {"n_quantiles": 5, "min_stock_per_bin": 3}
    )
    groups, bench = group_means_and_bench(factors, returns, 5, 3)
    for qi in range(1, 6):
        np.testing.assert_allclose(groups[qi - 1], produced[f"quantile_returns_Q{qi}"], equal_nan=True)
    finite = np.isfinite(returns)
    assert abs(float(bench[0]) - float(np.mean(returns[finite]))) < 1e-12
    assert abs(float(bench[0]) - float(bench[1])) < 1e-12


def test_single_factor_monotonic_book_is_balanced():
    dates = pd.bdate_range("2020-01-02", periods=4)
    stocks = [f"{i:06d}.SH" for i in range(40)]
    level = np.arange(40, dtype=np.float64)
    factor = pd.DataFrame(np.tile(level, (len(dates), 1)), index=dates, columns=stocks)
    fwd = pd.DataFrame(np.tile(level - 19.5, (len(dates), 1)), index=dates, columns=stocks)
    ctx = EvalContext(factor=factor, fwd_ret=fwd, universe_mask=None, horizon=5, label="t")
    result = FactorShapeMetric().compute(ctx, {"n_quantiles": 5, "min_stock_per_bin": 1})
    params = {"n_quantiles": 5, "min_stock_per_bin": 1}
    QuantileMetric().compute(ctx, params)
    cached = FactorShapeMetric().compute(ctx, params)
    assert cached.scalars == result.scalars
    assert result.scalars["mono_score"] == 1.0
    assert abs(result.scalars["long_contribution"] - 0.5) < 1e-12


def test_crossday_uses_quantile_means_and_drops_bench_series():
    dates, width, n_q = 6, 2, 4
    arrays = {}
    for qi in range(1, n_q + 1):
        block = np.zeros((dates, width), dtype=np.float64)
        block[:, 0] = qi * 0.01
        block[:, 1] = 0.01
        arrays[f"quantile_returns_Q{qi}"] = block
    arrays["shape_bench_return"] = np.full((dates, width), 0.025, dtype=np.float64)
    out = FactorShapeMetric().compute_crossday(arrays, {"n_quantiles": n_q})
    assert "shape_bench_return" not in arrays
    assert abs(out["mono_score"][0] - 1.0) < 1e-12
    assert np.isnan(out["mono_score"][1])
    # top 0.04, bottom 0.01, bench 0.025
    assert abs(out["long_contribution"][0] - (0.015 / 0.03)) < 1e-12
    assert np.isnan(out["long_contribution"][1])


def test_summary_keeps_scalar_column_names(tmp_path: Path):
    writer = BatchResultWriter(tmp_path)
    frame = writer.write_summary(
        {
            "mono_score": np.array([0.91, np.nan]),
            "long_contribution": np.array([0.55, 0.1]),
        },
        ["alpha", "flat"],
    )
    assert list(frame.columns) == ["factor_name", "mono_score", "long_contribution"]
    assert abs(float(frame.loc[0, "mono_score"]) - 0.91) < 1e-12
    assert pd.isna(frame.loc[1, "mono_score"])
    assert "mono_score_mean" not in frame.columns


def test_selecting_shape_pulls_quantile_into_the_batch():
    disc = MetricDiscoverer()
    planned = BatchEvalRunner.plan_metrics(disc, ["factor_shape"])
    daily = [metric.get_name() for metric in planned["daily"]]
    crossday = [metric.get_name() for metric in planned["crossday"]]
    assert daily.index("quantile") < daily.index("factor_shape")
    assert "factor_shape" in crossday
    meaning = {field.name: field.meaning for field in FactorShapeMetric().fields()}
    assert "0.80" in meaning["mono_score"]
    assert "60%" in meaning["long_contribution"]
    assert "20%" in meaning["long_contribution"]


def test_common_dates_per_factor_and_reverse_direction():
    arrays = {
        "quantile_returns_Q1": np.array([[.01, .04, .10], [np.nan, .04, np.nan], [.50, .60, .70]]),
        "quantile_returns_Q2": np.array([[.03, .00, np.nan], [.50, .00, .40], [.40, .50, .60]]),
        "shape_bench_return": np.array([[.02, .01, .02], [.10, .01, .10], [np.nan] * 3]),
    }
    out = FactorShapeMetric().compute_crossday(arrays, {"n_quantiles": 2})
    np.testing.assert_array_equal(out["shape_days"], [1, 2, 0])
    np.testing.assert_allclose(out["mono_score"], [1, -1, np.nan])
    np.testing.assert_allclose(out["long_contribution"], [.5, .25, np.nan])
    np.testing.assert_allclose(out["directional_long_contribution"], [.5, .75, np.nan])
