#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""截面矩阵核：单因子 compute 与批量 compute_matrix 共用。"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .context import BatchEvalContext, EvalContext
from .metric_result import MetricResult

try:
    from numba import njit as _njit
    from numba import prange as _prange
except ImportError:  # pragma: no cover
    _njit = None
    _prange = range


def _rank_cols_average_pd(arr: np.ndarray) -> np.ndarray:
    """pandas DataFrame.rank，口径与按列 Series.rank(method='average') 相同。"""
    work = np.where(np.isfinite(arr), arr, np.nan)
    out = pd.DataFrame(work).rank(axis=0, method="average").to_numpy(dtype=np.float64)
    counts = np.isfinite(work).sum(axis=0)
    if out.shape[1]:
        out[:, counts < 2] = np.nan
    return out


if _njit is not None:

    @_njit(cache=True)
    def _rank_cols_average_nb(arr: np.ndarray) -> np.ndarray:
        n, p = arr.shape
        out = np.full((n, p), np.nan)
        if n < 2 or p < 1:
            return out
        vals = np.empty(n, dtype=np.float64)
        idxs = np.empty(n, dtype=np.int64)
        for j in range(p):
            m = 0
            for i in range(n):
                v = arr[i, j]
                if np.isfinite(v):
                    vals[m] = v
                    idxs[m] = i
                    m += 1
            if m < 2:
                continue
            order = np.argsort(vals[:m])
            start = 0
            while start < m:
                end = start
                v0 = vals[order[start]]
                while end + 1 < m and vals[order[end + 1]] == v0:
                    end += 1
                avg = 0.5 * (start + end + 2)
                for k in range(start, end + 1):
                    out[idxs[order[k]], j] = avg
                start = end + 1
        return out

    @_njit(cache=True, parallel=True)
    def _rank_cube_masked_nb(
        cube: np.ndarray,
        mask: np.ndarray,
        min_obs: int,
        stride: int,
    ) -> np.ndarray:
        t_n, n, f = cube.shape
        out = np.full((t_n, n, f), np.nan)
        n_steps = (t_n + stride - 1) // stride
        for ti in _prange(n_steps):
            t = ti * stride
            n_row = 0
            for i in range(n):
                if mask[t, i]:
                    n_row += 1
            if n_row < min_obs:
                continue
            vals = np.empty(n, dtype=np.float64)
            idxs = np.empty(n, dtype=np.int64)
            for j in range(f):
                m = 0
                for i in range(n):
                    if mask[t, i]:
                        v = cube[t, i, j]
                        if np.isfinite(v):
                            vals[m] = float(v)
                            idxs[m] = i
                            m += 1
                if m < 2:
                    continue
                order = np.argsort(vals[:m])
                start = 0
                while start < m:
                    end = start
                    v0 = vals[order[start]]
                    while end + 1 < m and vals[order[end + 1]] == v0:
                        end += 1
                    avg = 0.5 * (start + end + 2)
                    for k in range(start, end + 1):
                        out[t, idxs[order[k]], j] = avg
                    start = end + 1
        return out

else:
    _rank_cols_average_nb = None
    _rank_cube_masked_nb = None


def rank_cols(values: np.ndarray) -> np.ndarray:
    """列内秩，平均处理并列。NaN / Inf 保持 NaN；有效数 < 2 的列全为 NaN。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    if arr.size == 0:
        return arr[:, 0] if squeeze else arr.copy()
    if _rank_cols_average_nb is not None:
        out = _rank_cols_average_nb(np.ascontiguousarray(arr))
    else:
        out = _rank_cols_average_pd(arr)
    return out[:, 0] if squeeze else out


def rank_cols_ordinal(values: np.ndarray) -> np.ndarray:
    """列内顺序秩（并列不平均），与 doc math_utils.rank_cols 一致。NaN 保持 NaN。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    n, p = arr.shape
    out = np.full((n, p), np.nan, dtype=np.float64)
    for j in range(p):
        col = arr[:, j]
        valid = ~np.isnan(col)
        nv = int(valid.sum())
        if nv < 2:
            continue
        vals = col[valid]
        order = vals.argsort()
        ranks = np.empty(nv, dtype=np.float64)
        ranks[order] = np.arange(1, nv + 1, dtype=np.float64)
        out[valid, j] = ranks
    return out[:, 0] if squeeze else out


def rank_1d_average(values: np.ndarray) -> np.ndarray:
    """一维平均秩；非有限位置保持 NaN。"""
    return rank_cols(np.asarray(values, dtype=np.float64).reshape(-1))


def rank_cube_masked(
    cube: np.ndarray,
    mask: np.ndarray,
    *,
    min_obs: int = 10,
    stride: int = 1,
) -> np.ndarray:
    """对 (日期, 股票, 因子) cube 做截面平均秩。

    只在 ``mask[t]`` 为 True 的股票上排名，与 ``rank_cols(cube[t, mask[t]])`` 一致。
    有效股票数 < min_obs 的日期整段为 NaN。``stride`` 只计算抽样日。
    """
    cube_a = np.asarray(cube)
    mask_a = np.asarray(mask, dtype=bool)
    if cube_a.ndim != 3:
        raise ValueError("cube 必须是 (T, N, F)")
    if mask_a.shape != cube_a.shape[:2]:
        raise ValueError("mask 形状必须是 (T, N)")
    stride = max(1, int(stride))
    min_obs = int(min_obs)
    if _rank_cube_masked_nb is not None:
        return _rank_cube_masked_nb(
            np.ascontiguousarray(cube_a),
            np.ascontiguousarray(mask_a),
            min_obs,
            stride,
        )
    t_n, _n, _f = cube_a.shape
    out = np.full(cube_a.shape, np.nan, dtype=np.float64)
    for t in range(0, t_n, stride):
        row = mask_a[t]
        if int(row.sum()) < min_obs:
            continue
        out[t, row, :] = rank_cols(np.asarray(cube_a[t, row, :], dtype=np.float64))
    return out


def pearson_cols(left: np.ndarray, right: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """两张 (n, p) 矩阵按列 Pearson：left[:, j] 对 right[:, j]。"""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
        b = b[:, None]
    valid = np.isfinite(a) & np.isfinite(b)
    count = valid.sum(axis=0)
    az = np.where(valid, a, 0.0)
    bz = np.where(valid, b, 0.0)
    cnt = np.maximum(count, 1)
    am = az.sum(axis=0) / cnt
    bm = bz.sum(axis=0) / cnt
    ac = np.where(valid, a - am, 0.0)
    bc = np.where(valid, b - bm, 0.0)
    cov = (ac * bc).sum(axis=0)
    va = (ac * ac).sum(axis=0)
    vb = (bc * bc).sum(axis=0)
    den = np.sqrt(va * vb)
    out = np.full(a.shape[1], np.nan, dtype=np.float64)
    ok = (count >= min_obs) & (den > 1e-15)
    np.divide(cov, den, out=out, where=ok)
    return out


def pearson_pairwise(factors: np.ndarray, returns: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """factors (n, p) 与 returns (n,) 的列 Pearson。"""
    f = np.asarray(factors, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if f.ndim == 1:
        f = f[:, None]
    valid = np.isfinite(f) & np.isfinite(r)[:, None]
    count = valid.sum(axis=0)
    fz = np.where(valid, f, 0.0)
    rz = np.where(valid, r[:, None], 0.0)
    cnt = np.maximum(count, 1)
    f_mean = fz.sum(axis=0) / cnt
    r_mean = rz.sum(axis=0) / cnt
    fc = np.where(valid, f - f_mean, 0.0)
    rc = np.where(valid, r[:, None] - r_mean, 0.0)
    cov = (fc * rc).sum(axis=0)
    var_f = (fc * fc).sum(axis=0)
    var_r = (rc * rc).sum(axis=0)
    den = np.sqrt(var_f * var_r)
    out = np.full(f.shape[1], np.nan, dtype=np.float64)
    ok = (count >= min_obs) & (den > 1e-15)
    np.divide(cov, den, out=out, where=ok)
    return out


def spearman_pairwise(factors: np.ndarray, returns: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """组内 Spearman：先取因子与收益都有效的交集再排名。"""
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    valid = np.isfinite(f) & np.isfinite(r)[:, None]
    masked_f = np.where(valid, f, np.nan)
    masked_r = np.where(valid, r[:, None], np.nan)
    return pearson_cols(rank_cols(masked_f), rank_cols(masked_r), min_obs=min_obs)


def rank_ic_pairwise(factors: np.ndarray, returns: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """截面 RankIC，与 doc RankIC 一致：因子在股票池内顺序排名，收益单独平均秩，再 Pearson。"""
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    f_ranks = rank_cols_ordinal(f)
    r_ranks = np.full(r.shape[0], np.nan, dtype=np.float64)
    valid_r = np.isfinite(r)
    if int(valid_r.sum()) >= min_obs:
        r_ranks[valid_r] = pd.Series(r[valid_r]).rank(method="average").to_numpy(dtype=np.float64)
    return pearson_pairwise(f_ranks, r_ranks, min_obs=min_obs)


def assign_quantiles(factors: np.ndarray, n_q: int) -> np.ndarray:
    """列内等频分位 1..n_q：ceil(rank/N*n_q)，并列不平均。无效为 0。"""
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
        squeeze = True
    else:
        squeeze = False
    n, p = f.shape
    q = np.zeros((n, p), dtype=np.int32)
    n_q = int(n_q)
    for j in range(p):
        col = f[:, j]
        valid = ~np.isnan(col)
        nv = int(valid.sum())
        if nv < n_q:
            continue
        vals = col[valid]
        order = vals.argsort()
        ranks = np.empty(nv, dtype=np.float64)
        ranks[order] = np.arange(1, nv + 1, dtype=np.float64)
        bins = np.ceil(ranks / nv * n_q).astype(np.int32)
        np.clip(bins, 1, n_q, out=bins)
        q[valid, j] = bins
    return q[:, 0] if squeeze else q


def assign_quantiles_on_returns(
    factors: np.ndarray, returns: Optional[np.ndarray], n_q: int
) -> np.ndarray:
    """按 T 日因子分桶。returns 不参与分组，避免未来缺失改写分位边界。"""
    del returns
    return assign_quantiles(factors, n_q)


def quality_stats(factors: np.ndarray, extreme_threshold: float = 3.0) -> Dict[str, np.ndarray]:
    f = np.asarray(factors, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    n, p = f.shape
    nan_mask = ~np.isfinite(f)
    n_valid = (~nan_mask).sum(axis=0).astype(np.float64)
    n_missing = nan_mask.sum(axis=0).astype(np.float64)
    n_total = float(n)
    coverage = n_valid / n_total if n_total else np.full(p, np.nan)
    unique_count = np.empty(p, dtype=np.float64)
    for j in range(p):
        col = f[~nan_mask[:, j], j]
        unique_count[j] = float(len(np.unique(col))) if col.size else np.nan
    unique_rate = np.where(n_valid > 0, unique_count / n_valid, np.nan)
    mu = np.nanmean(f, axis=0)
    std = np.nanstd(f, axis=0, ddof=1)
    extreme = np.full(p, np.nan)
    for j in range(p):
        if n_valid[j] <= 0:
            continue
        if not np.isfinite(std[j]) or std[j] <= 1e-15:
            extreme[j] = 0.0
            continue
        col = f[~nan_mask[:, j], j]
        extreme[j] = float(np.mean(np.abs(col - mu[j]) > extreme_threshold * std[j]))
    q75 = np.nanpercentile(f, 75, axis=0)
    q25 = np.nanpercentile(f, 25, axis=0)
    return {
        "coverage_rate": coverage,
        "missing_rate": n_missing / n_total if n_total else np.full(p, np.nan),
        "missing_samples": n_missing,
        "valid_samples": n_valid,
        "total_samples": np.full(p, n_total),
        "unique_count": unique_count,
        "unique_rate": unique_rate,
        "extreme_value_ratio": extreme,
        "iqr": q75 - q25,
    }


def nan_skew(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = np.sum(np.isfinite(x), axis=0).astype(np.float64)
    mu = np.nanmean(x, axis=0)
    xc = x - mu
    m2 = np.nanmean(xc ** 2, axis=0)
    m3 = np.nanmean(xc ** 3, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g1 = m3 / np.power(m2, 1.5)
        adj = np.sqrt(n * (n - 1)) / np.maximum(n - 2, 1.0)
        out = adj * g1
    out[n < 3] = np.nan
    return out


def nan_kurtosis(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = np.sum(np.isfinite(x), axis=0).astype(np.float64)
    mu = np.nanmean(x, axis=0)
    xc = x - mu
    m2 = np.nanmean(xc ** 2, axis=0)
    m4 = np.nanmean(xc ** 4, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g2 = m4 / np.power(m2, 2) - 3.0
    out = g2
    out[n < 4] = np.nan
    return out


def quantile_bin(x: np.ndarray, n_bins: int) -> np.ndarray:
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    bins = np.empty(n, dtype=np.int32)
    bins[order] = np.minimum(np.arange(n) * n_bins // n, n_bins - 1)
    return bins


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """一维距离相关。调用方应先降采样。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 10:
        return float("nan")
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    a = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()
    b = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean()
    dcov = float(np.mean(a * b))
    dvar_x = float(np.mean(a * a))
    dvar_y = float(np.mean(b * b))
    den = np.sqrt(dvar_x * dvar_y)
    if den <= 0:
        return float("nan")
    return float(np.sqrt(max(dcov / den, 0.0)))


def spearman_corr_matrix(factors: np.ndarray, min_obs: int = 20) -> np.ndarray:
    """factors (n_stocks, n_factors) 的截面 Spearman 相关。"""
    ranked = rank_cols(factors)
    p = ranked.shape[1]
    out = np.full((p, p), np.nan, dtype=np.float64)
    valid_n = np.isfinite(ranked).sum(axis=0)
    centered = ranked - np.nanmean(ranked, axis=0)
    centered = np.where(np.isfinite(ranked), centered, 0.0)
    gram = centered.T @ centered
    norms = np.sqrt(np.diag(gram))
    den = norms[:, None] * norms[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(den > 0, gram / den, np.nan)
    enough = (valid_n[:, None] >= min_obs) & (valid_n[None, :] >= min_obs)
    out[enough] = corr[enough]
    np.fill_diagonal(out, 1.0)
    return out


def spearman_from_ranks(
    left_ranks: np.ndarray, right_ranks: np.ndarray, min_obs: int = 20
) -> np.ndarray:
    """已排名矩阵的 Spearman 交叉块，口径与 ``spearman_cross_corr`` 相同。"""
    ra = np.asarray(left_ranks, dtype=np.float64)
    rb = np.asarray(right_ranks, dtype=np.float64)
    if ra.ndim == 1:
        ra = ra[:, None]
    if rb.ndim == 1:
        rb = rb[:, None]
    ok_a = np.isfinite(ra)
    ok_b = np.isfinite(rb)
    na = ok_a.sum(axis=0)
    nb = ok_b.sum(axis=0)
    mean_a = np.where(na > 0, np.where(ok_a, ra, 0.0).sum(axis=0) / np.maximum(na, 1), 0.0)
    mean_b = np.where(nb > 0, np.where(ok_b, rb, 0.0).sum(axis=0) / np.maximum(nb, 1), 0.0)
    ca = np.where(ok_a, ra - mean_a, 0.0)
    cb = np.where(ok_b, rb - mean_b, 0.0)
    gram = ca.T @ cb
    den = np.sqrt((ca * ca).sum(axis=0))[:, None] * np.sqrt((cb * cb).sum(axis=0))[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(den > 0, gram / den, np.nan)
    enough = (na[:, None] >= min_obs) & (nb[None, :] >= min_obs)
    return np.where(enough, corr, np.nan)


def spearman_cross_corr(
    left: np.ndarray, right: np.ndarray, min_obs: int = 20
) -> np.ndarray:
    """left (n_stocks, p) 与 right (n_stocks, q) 的截面 Spearman 交叉块。

    排名口径与 ``spearman_corr_matrix`` 一致（各列在自身有效集上排名），
    这样批内对角块与跨批非对角块可以直接拼成同一张相关矩阵。
    """
    return spearman_from_ranks(
        rank_cols(np.asarray(left, dtype=np.float64)),
        rank_cols(np.asarray(right, dtype=np.float64)),
        min_obs=min_obs,
    )


def accumulate_spearman_cross_corr(
    left_ranks: np.ndarray,
    right_ranks: np.ndarray,
    mask: np.ndarray,
    *,
    min_obs: int = 20,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """对已排名 cube 按日累加 Spearman 交叉块及有效天数。"""
    ra = np.asarray(left_ranks)
    rb = np.asarray(right_ranks)
    mask_a = np.asarray(mask, dtype=bool)
    stride = max(1, int(stride))
    min_obs = int(min_obs)
    p = int(ra.shape[2])
    q = int(rb.shape[2])
    block = np.zeros((p, q), dtype=np.float64)
    block_n = np.zeros((p, q), dtype=np.float64)
    t_n = int(ra.shape[0])
    for t in range(0, t_n, stride):
        row = mask_a[t]
        if int(row.sum()) < min_obs:
            continue
        corr = spearman_from_ranks(ra[t, row], rb[t, row], min_obs=min_obs)
        finite = np.isfinite(corr)
        np.add(block, corr, out=block, where=finite)
        block_n += finite
    return block, block_n


def nan_cumsum(values: np.ndarray) -> np.ndarray:
    """skipna 累计：NaN 当 0 累加，位置仍写出当前和（对齐 pandas skipna=True）。"""
    filled = np.where(np.isfinite(values), values, 0.0)
    return np.cumsum(filled, axis=0)


def prior_rolling_zscore(
    series: pd.Series,
    *,
    window: int = 252,
    min_history: int = 60,
    ddof: int = 1,
) -> pd.Series:
    """严格 t 以前 rolling 窗口的 Z 分数；当前值不参与阈值。"""
    window = int(window)
    min_history = int(min_history)
    if window < 2:
        raise ValueError("window 必须至少为 2")
    if min_history < 1 or min_history > window:
        raise ValueError("min_history 无效")
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    prior = values.shift(1)
    rolling = prior.rolling(window=window, min_periods=1)
    count = rolling.count()
    mean = rolling.mean()
    std = rolling.std(ddof=ddof)
    result = (values - mean) / std
    valid = values.notna() & (count >= min_history) & np.isfinite(std) & (std > 0.0)
    return result.where(valid).astype("float64")


def causal_percentile(series: pd.Series, *, min_prior: int = 252) -> pd.Series:
    """当前值相对严格历史经验分位；相同值按 <= 计数。"""
    from bisect import bisect_right, insort

    min_prior = int(min_prior)
    history: list[float] = []
    output: list[float] = []
    for raw in pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64"):
        if not np.isfinite(raw):
            output.append(float("nan"))
            continue
        value = float(raw)
        output.append(
            bisect_right(history, value) / len(history) if len(history) >= min_prior else float("nan")
        )
        insort(history, value)
    return pd.Series(output, index=series.index, dtype="float64")


def rolling_nanmean(values: np.ndarray, window: int) -> np.ndarray:
    """列向滚动均值；窗口长度够了就对窗口做 nanmean，不要求窗口内全部有效。"""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if window <= 1:
        return values.astype(np.float64, copy=True)
    n = values.shape[0]
    filled = np.where(np.isfinite(values), values, 0.0)
    csum = np.nancumsum(filled, axis=0)
    ccnt = np.cumsum(np.isfinite(values).astype(np.float64), axis=0)
    for i in range(window - 1, n):
        lo = i - window
        s = csum[i] - (csum[lo] if lo >= 0 else 0)
        c = ccnt[i] - (ccnt[lo] if lo >= 0 else 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i] = np.where(c > 0, s / np.maximum(c, 1.0), np.nan)
    return out


def auto_direction_signs(
    rank_ic: np.ndarray, *, lookback: int = 250, min_periods: int = 20
) -> np.ndarray:
    """第 t 日方向只用 [t-lookback, t) 的 RankIC；不足 min_periods 为 NaN；均值为 0 时 +1。"""
    values = np.asarray(rank_ic, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("rank_ic 必须是一维数组")
    signs = np.full(values.shape, np.nan, dtype=np.float64)
    for pos in range(values.size):
        start = max(0, pos - lookback)
        finite = values[start:pos]
        finite = finite[np.isfinite(finite)]
        if finite.size < min_periods:
            continue
        signs[pos] = 1.0 if float(np.mean(finite)) >= 0.0 else -1.0
    return signs


def icir_row(daily: np.ndarray) -> np.ndarray:
    """``mean/std``，形状 (1, n_factors)。"""
    mean = np.nanmean(daily, axis=0)
    std = np.nanstd(daily, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(std > 0, mean / std, np.nan)[None, :]


def expanding_icir(daily: np.ndarray) -> np.ndarray:
    """逐日 expanding IR：``mean(IC_1..t) / std(IC_1..t, ddof=1)``。

    ``daily`` 形状 ``(n_dates, n_factors)``，输出同形。
    """
    x = np.asarray(daily, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n_dates, n_factors = x.shape
    out = np.full((n_dates, n_factors), np.nan, dtype=np.float64)
    count = np.zeros(n_factors, dtype=np.float64)
    cumsum = np.zeros(n_factors, dtype=np.float64)
    cumsum_sq = np.zeros(n_factors, dtype=np.float64)
    for t in range(n_dates):
        row = x[t]
        valid = np.isfinite(row)
        count[valid] += 1.0
        cumsum[valid] += row[valid]
        cumsum_sq[valid] += row[valid] ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = cumsum / np.maximum(count, 1.0)
            var = (cumsum_sq - cumsum * mean) / np.maximum(count - 1.0, 1.0)
            ir = np.where((count > 1) & (var > 1e-30), mean / np.sqrt(var), np.nan)
        out[t] = ir
    return out


def newey_west_mean_se(values: np.ndarray, lags: int) -> float:
    """IC 均值的 Bartlett Newey-West 标准误。滞后为 0 时等于样本标准差 / sqrt(n)。"""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return float("nan")
    centered = x - float(np.mean(x))
    gamma0 = float(np.dot(centered, centered) / n)
    if not np.isfinite(gamma0) or gamma0 <= 0:
        return float("nan")
    lag = max(0, min(int(lags), n - 1))
    long_run = gamma0
    for j in range(1, lag + 1):
        gamma = float(np.dot(centered[j:], centered[:-j]) / n)
        weight = 1.0 - j / (lag + 1.0)
        long_run += 2.0 * weight * gamma
    if not np.isfinite(long_run) or long_run < 0:
        long_run = gamma0
    sample_std = float(np.sqrt(np.dot(centered, centered) / (n - 1)))
    scale = float(np.sqrt(long_run / gamma0))
    return sample_std * scale / float(np.sqrt(n))


def hac_fields(values: np.ndarray, horizon: int) -> Dict[str, float]:
    """持有期重叠时的显著性：滞后 = horizon - 1，t = 均值 / HAC 标准误。"""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    lags = max(0, int(horizon) - 1)
    if x.size == 0:
        return {"hac_se": float("nan"), "hac_t": float("nan"), "hac_lags": float(lags)}
    mean = float(np.mean(x))
    se = newey_west_mean_se(x, lags)
    t_stat = float(mean / se) if np.isfinite(se) and se > 0 and np.isfinite(mean) else float("nan")
    return {"hac_se": se, "hac_t": t_stat, "hac_lags": float(lags)}


def summarize_daily(series: pd.Series) -> Dict[str, float]:
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(clean))
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "icir": float("nan"), "positive_ratio": float("nan"), "n_days": 0}
    values = clean.to_numpy(dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else float("nan")
    icir = float(mean / std) if n > 1 and std > 0 and np.isfinite(std) else float("nan")
    return {
        "mean": mean,
        "std": std,
        "icir": icir,
        "positive_ratio": float(np.mean(values > 0)),
        "n_days": n,
    }


def barra_row(ctx: EvalContext, date_i: int, style_names: Tuple[str, ...]) -> Optional[np.ndarray]:
    raw = ctx.intermediates.get("style_raw")
    if not isinstance(raw, Mapping):
        return None
    cols = []
    n_stocks = ctx.factor.shape[1]
    for name in style_names:
        panel = raw.get(name)
        if panel is None:
            cols.append(np.full(n_stocks, np.nan))
            continue
        row = panel.reindex(index=ctx.factor.index, columns=ctx.factor.columns)
        cols.append(row.to_numpy(dtype=np.float64)[date_i])
    return np.column_stack(cols)


def apply_daily_matrix(metric, ctx: EvalContext, params: Mapping) -> Dict[str, pd.Series]:
    """把 compute_matrix 逐日套到单因子宽表上。"""
    factor = ctx.masked_factor()
    fwd = ctx.masked_fwd_ret()
    values = factor.to_numpy(dtype=np.float64, copy=False)
    rets = fwd.to_numpy(dtype=np.float64, copy=False)
    mask_arr = None
    if ctx.universe_mask is not None:
        mask_arr = ctx.universe_mask.to_numpy(dtype=bool, copy=False)
    n_dates = values.shape[0]
    buckets: Dict[str, list] = {}
    from .exposure_engine import RAW_STYLE_NAMES, SIZE_NAME, transform_style_arrays

    style_panels = None
    if "style_raw" in getattr(metric, "engine_requires", ()):
        style_panels = ctx.intermediates.get("standardized_styles")
        if style_panels is None:
            model = ctx.intermediates.get("style_exposures")
            raw = ctx.intermediates.get("style_raw") or {}
            if model is not None:
                panels = model.align(factor.index, factor.columns).panels
                style_panels = {k: v.to_numpy(copy=False) for k, v in panels.items() if k in RAW_STYLE_NAMES}
            elif SIZE_NAME in raw:
                data = {k: v.reindex(index=factor.index, columns=factor.columns).to_numpy(copy=False)
                        for k, v in raw.items() if k in RAW_STYLE_NAMES}
                use = mask_arr if mask_arr is not None else np.ones(values.shape, bool)
                style_panels = transform_style_arrays(data, use)
            ctx.intermediates["standardized_styles"] = style_panels
    for i in range(n_dates):
        mask = mask_arr[i] if mask_arr is not None else np.ones(values.shape[1], dtype=bool)
        barra = size = None
        if style_panels:
            size = style_panels[SIZE_NAME][i]
            barra = np.column_stack([style_panels[k][i] if k in style_panels else np.full(size.shape, np.nan)
                                     for k in RAW_STYLE_NAMES])
        batch = BatchEvalContext(
            factors=values[i, :, None],
            returns=rets[i],
            mask=mask,
            barra=barra,
            size=size,
            date=str(factor.index[i]),
            n_quantiles=int(params.get("n_quantiles", 10)),
            min_obs=int(params.get("min_obs", 10)),
        )
        day = metric.compute_matrix(batch, params)
        for key, arr in day.items():
            vec = np.asarray(arr, dtype=np.float64).reshape(-1)
            buckets.setdefault(key, []).append(float(vec[0]) if vec.size else float("nan"))
    index = factor.index
    return {
        key: pd.Series(vals, index=index, name=key, dtype="float64")
        for key, vals in buckets.items()
    }


def result_from_daily(
    daily: Mapping[str, pd.Series],
    *,
    extra_scalars: Optional[Mapping[str, float]] = None,
    primary: Optional[str] = None,
    extra_series: Optional[Mapping[str, pd.Series]] = None,
) -> MetricResult:
    series = {key: value.astype("float64") for key, value in daily.items()}
    if extra_series:
        series.update(extra_series)
    key = primary or (next(iter(daily)) if daily else None)
    scalars: Dict[str, float] = {}
    if key is not None:
        scalars.update(summarize_daily(daily[key]))
    if extra_scalars:
        scalars.update(dict(extra_scalars))
    return MetricResult(scalars=scalars, series=series)
