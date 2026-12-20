#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分层形态：全期 Spearman 秩单调性，以及多头收益贡献占比。

公式只在本指标内。全库日度分组收益沿用 quantile 已写出的
``quantile_returns_Q*``，本指标不另画一套分层，也不把门槛判断写进数值。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from ..base_metric import BaseMetric
from ..context import BatchEvalContext, EvalContext
from ..field_doc import FieldDoc
from ..matrix_utils import assign_quantiles
from ..metric_result import MetricResult
from ..param_spec import HORIZON_PARAM, UNIVERSE_PARAM
from .quantile_metric import MIN_PER_BIN_PARAM, N_QUANTILES_PARAM, _group_mean

# 全库里只作跨日输入，写出 summary 前删掉，避免多一列基准收益。
_BENCH_KEY = "shape_bench_return"

_MONO_MEANING = (
    "组别按因子从低到高排序后，全期平均日收益向量 g 与序号 1..K 的 Spearman 相关。"
    "完美单调为 +1（正向）或 -1（反向）。"
    "只在所有分组和基准均有效的日期计算。组合搜索默认筛选绝对值 ≥ 0.80。"
)
_LONG_MEANING = (
    "高分组贡献 = (最高组收益 − 股票池等权收益) / (最高组收益 − 最低组收益)。"
    "三者取共同有效日的费前平均远期收益。基准为当日股票池有效收益的等权均值。"
    "例如 60% 表示高分组相对基准贡献了两端价差的六成，20% 表示两成。比例可以超出 [0, 1]。"
)
_DIRECTION_MEANING = (
    "按全期秩单调性选多头端，正向取最高组，反向取最低组。"
    "多头相对等权基准的超额收益除以多空价差。方向不明或价差接近零时留空，仅用于样本内描述。"
)


def spearman_mono_score(group_means: np.ndarray) -> float:
    """SpearmanCorr(1..K, g)。g 里有缺失、或各组收益没有差别时没有定义。"""
    g = np.asarray(group_means, dtype=np.float64).reshape(-1)
    if g.size < 2 or not np.isfinite(g).all():
        return float("nan")
    if float(np.max(g) - np.min(g)) <= 1e-15:
        return float("nan")
    index = np.arange(1, g.size + 1, dtype=np.float64)
    rx = index - index.mean()
    ry = _average_rank(g)
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def long_contribution_ratio(top: float, bottom: float, bench: float) -> float:
    """(R_top - R_bench) / (R_top - R_bottom)。价差接近 0 时没有定义。"""
    if not (np.isfinite(top) and np.isfinite(bottom) and np.isfinite(bench)):
        return float("nan")
    den = float(top) - float(bottom)
    if abs(den) <= 1e-12:
        return float("nan")
    return (float(top) - float(bench)) / den


def group_means_and_bench(
    factors: np.ndarray,
    returns: np.ndarray,
    n_q: int,
    min_per: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """一天的各组等权收益 (K, n_factors)，以及股票池等权收益 (n_factors,)。"""
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    n_q = int(n_q)
    labels = assign_quantiles(f, n_q)
    groups = np.vstack([_group_mean(r, labels, qi, min_per) for qi in range(1, n_q + 1)])
    finite = np.isfinite(r)
    bench_value = float(np.mean(r[finite])) if int(finite.sum()) else float("nan")
    bench = np.full(f.shape[1], bench_value, dtype=np.float64)
    return groups, bench


def _average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    n = values.size
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    return ranks


def _summarize(rows: np.ndarray) -> Dict[str, float]:
    """每行依次为 Q1..QK 和当日基准。不同因子的可用日期可不同。"""
    valid = np.isfinite(rows).all(axis=1)
    days = int(valid.sum())
    mono = high = directional = float("nan")
    if days and rows.shape[1] >= 3:
        means = rows[valid].mean(axis=0, dtype=np.float64)
        mono = spearman_mono_score(means[:-1])
        high = long_contribution_ratio(means[-2], means[0], means[-1])
        if mono > 0:
            directional = high
        elif mono < 0:
            directional = long_contribution_ratio(means[0], means[-2], means[-1])
    return {
        "mono_score": mono,
        "long_contribution": high,
        "directional_long_contribution": directional,
        "shape_days": days,
    }


class FactorShapeMetric(BaseMetric):
    name = "factor_shape"
    dimension = "预测力"
    description = (
        "共同有效日的各组平均远期收益与组序的秩相关，以及高分组和按方向选择的多头端对价差的贡献。"
    )
    cost = "panel"
    produces = ()
    # 分组日收益由 quantile 写入 quantile_returns_Q*；声明它产出的中间量，选中本指标时会带上 quantile。
    requires = ("quantile_labels",)

    def params(self) -> Sequence[Any]:
        return (HORIZON_PARAM, UNIVERSE_PARAM, N_QUANTILES_PARAM, MIN_PER_BIN_PARAM)

    def fields(self) -> Sequence[FieldDoc]:
        return (
            FieldDoc("mono_score", "预测力", "秩单调性", _MONO_MEANING),
            FieldDoc("long_contribution", "预测力", "高分组贡献", _LONG_MEANING),
            FieldDoc("directional_long_contribution", "预测力", "多头贡献", _DIRECTION_MEANING),
            FieldDoc("shape_days", "预测力", "形态有效日", "所有分组和等权基准同时有有效收益的交易日数。"),
        )

    def compute_matrix(self, batch_ctx: BatchEvalContext, params: Mapping[str, Any]) -> Dict[str, Any]:
        """当日股票池等权远期收益，按因子重复。分组收益不在这里重算。"""
        del params
        factors = np.asarray(batch_ctx.masked_factors())
        n_factors = int(factors.shape[1]) if factors.ndim == 2 else 1
        returns = batch_ctx.masked_returns()
        if returns is None:
            bench = np.full(n_factors, np.nan, dtype=np.float64)
        else:
            bench = _broadcast_bench(returns, n_factors)
        return {_BENCH_KEY: bench}

    def compute(self, ctx: EvalContext, params: Mapping[str, Any]) -> MetricResult:
        n_q = int(params.get("n_quantiles", 10))
        min_per = int(params.get("min_stock_per_bin", 10))
        factor = ctx.masked_factor()
        fwd = ctx.masked_fwd_ret()
        if factor.empty or n_q < 2:
            return MetricResult(scalars=_summarize(np.empty((0, 3))))
        cached = ctx.intermediates.get("quantile_gross")
        if cached is not None and cached[:2] == (n_q, min_per):
            daily = cached[2].reindex(factor.index)
            bench = fwd.where(np.isfinite(fwd)).mean(axis=1).reindex(factor.index)
            return MetricResult(scalars=_summarize(np.column_stack((daily, bench))))
        rows = np.empty((len(factor), n_q + 1), dtype=np.float64)
        for i, date in enumerate(factor.index):
            groups, bench = group_means_and_bench(
                factor.loc[date].to_numpy(dtype=np.float64),
                fwd.loc[date].to_numpy(dtype=np.float64),
                n_q,
                min_per,
            )
            rows[i, :-1] = groups[:, 0]
            rows[i, -1] = bench[0]
        return MetricResult(scalars=_summarize(rows))

    def compute_crossday(
        self, arrays: Mapping[str, Any], params: Mapping[str, Any]
    ) -> Dict[str, np.ndarray]:
        """逐因子归约，复用分层日收益，不复制整个三维面板。"""
        n_q = int(params.get("n_quantiles", 10))
        bench = arrays.get(_BENCH_KEY)
        if isinstance(arrays, dict):
            arrays.pop(_BENCH_KEY, None)
        if bench is None or n_q < 2:
            return {}
        bench = np.asarray(bench)
        if bench.ndim == 1:
            bench = bench[:, None]
        groups = []
        for qi in range(1, n_q + 1):
            group = np.asarray(arrays.get(f"quantile_returns_Q{qi}"))
            if group.ndim == 1:
                group = group[:, None]
            if group.shape != bench.shape:
                raise ValueError(f"分层收益 Q{qi} 与基准形状不一致")
            groups.append(group)
        width = bench.shape[1]
        result = {field.name: np.empty(width) for field in self.fields()}
        for j in range(width):
            rows = np.column_stack([g[:, j] for g in groups] + [bench[:, j]])
            for key, value in _summarize(rows).items():
                result[key][j] = value
        return result


def _broadcast_bench(returns: np.ndarray, n_factors: int) -> np.ndarray:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    finite = np.isfinite(r)
    value = float(np.mean(r[finite])) if int(finite.sum()) else float("nan")
    return np.full(n_factors, value, dtype=np.float64)
