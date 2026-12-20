#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组合筛选用的截面残差、顶组费后收益和费后 RankIC。

费后多头收益与 FactorEvaluates 的顶组扣费一致：首日只扣买入费，之后按
顶组换手乘完整买卖费率。换手是相邻两日成员变动率 ``1 - overlap / total``。

费后 RankIC 仍是截面 Spearman。实施成本记在顶组股票的远期收益上：首日顶组
每只扣买入费，之后只有新进入顶组的股票扣完整买卖费。这样顶组平均收益下降
``换手 × 费率``，和费后多头收益是同一笔费用。留在组内的股票不重复扣费。

分层和 RankIC 按整张日期×股票面板一次算完，排名口径与评估模块一致：
因子用顺序秩（并列不平均），收益用平均秩。

进入筛选前，因子先在每个截面上按 3 倍标准差去极值，再做等权 z-score。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from FactorEvaluates.matrix_utils import rank_cols_ordinal
from FactorPreprocess.panel import preprocess_factor

# 残差能量不超过原因子能量的这一比例时，视为没有新增信号。
# 1e-8 对应残差标准差约为原因子的万分之一，只吃掉数值上的线性复制。
_REL_ENERGY = 1e-8
# 原始因子截面标准差低于「幅度 × 该值」时，argsort 只会按存储顺序分层。
_FLAT_STD = 1e-8
# 标准化后 Gram 矩阵的相对奇异值低于该值时，该方向不参与拟合。
_PINV_RCOND = 1e-8
# 一次多元回归在内存里保留的标准化自变量上限。
_CHUNK_BYTES = 64 * 1024 * 1024
# 排序与扣费会同时生成多个矩阵，限制每个临时矩阵的元素数。
_BLOCK_CELLS = 500_000


@dataclass(frozen=True)
class LongBook:
    """顶组日度收益。``net`` 已扣费，首日换手为空。"""

    gross: np.ndarray
    turnover: np.ndarray
    net: np.ndarray

    def mean_net(self, min_days: int) -> float:
        clean = self.net[np.isfinite(self.net)]
        if int(clean.size) < int(min_days):
            return float("nan")
        return float(clean.mean())


def daily_quantiles(factor: np.ndarray, n_quantiles: int) -> np.ndarray:
    """每个交易日在截面上分层。无效样本为 0，有效分层为 1..n_quantiles。"""
    values = np.asarray(factor, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("因子面板必须是 (日期, 股票)")
    groups = int(n_quantiles)
    ranks, counts = _ordinal_ranks(values)
    return _labels_from_ranks(ranks, counts, groups)


def residualize(candidate: np.ndarray, incumbent: np.ndarray) -> np.ndarray:
    """每个交易日把候选因子截面回归到一个已有因子上，返回残差。

    回归带截距，只用当天两列都有限的股票。已有因子在截面上没有波动时，
    残差是候选因子去掉截面均值。和已有因子几乎共线、或有效股票少于 3 只时，
    当天整行记为缺失。
    """
    y = np.asarray(candidate, dtype=np.float64)
    x = np.asarray(incumbent, dtype=np.float64)
    if y.shape != x.shape or y.ndim != 2:
        raise ValueError("残差回归的两个面板形状必须同为 (日期, 股票)")
    valid = np.isfinite(y) & np.isfinite(x)
    count = valid.sum(axis=1)
    y0 = np.where(valid, y, 0.0)
    x0 = np.where(valid, x, 0.0)
    denom = np.maximum(count, 1).astype(np.float64)
    x_mean = x0.sum(axis=1) / denom
    y_mean = y0.sum(axis=1) / denom
    xc = np.where(valid, x - x_mean[:, None], 0.0)
    yc = np.where(valid, y - y_mean[:, None], 0.0)
    var = (xc * xc).sum(axis=1)
    cov = (xc * yc).sum(axis=1)
    beta = np.divide(cov, var, out=np.zeros(y.shape[0], dtype=np.float64), where=var > 1e-18)
    fitted = y_mean[:, None] + beta[:, None] * (x - x_mean[:, None])
    resid = np.where(valid, y - fitted, np.nan)
    resid_energy = np.nansum(np.where(np.isfinite(resid), resid * resid, 0.0), axis=1)
    y_energy = np.sum(yc * yc, axis=1)
    flat = (count >= 3) & (resid_energy <= _REL_ENERGY * y_energy + 1e-18)
    resid[flat, :] = np.nan
    resid[count < 3, :] = np.nan
    return resid


def residualize_on(candidate: np.ndarray, incumbents: Sequence[np.ndarray]) -> np.ndarray:
    """每个交易日把候选因子截面回归到当前组合的全部因子上，返回残差。

    回归带截距，只用当天各列都有限的股票。各自变量先做截面标准化，
    共线方向用相对奇异值截断丢掉。只有一个已有因子时与 ``residualize`` 相同。
    残差能量过低、或有效股票少于 3 只时，当天整行记为缺失。
    """
    y = np.asarray(candidate, dtype=np.float64)
    columns = [np.asarray(item, dtype=np.float64) for item in incumbents]
    if not columns:
        raise ValueError("组合残差至少要有一个已有因子")
    if y.ndim != 2 or any(col.ndim != 2 or col.shape != y.shape for col in columns):
        raise ValueError("残差回归的面板形状必须同为 (日期, 股票)")
    n_days, n_names = y.shape
    out = np.empty(y.shape, dtype=np.float64)
    cells = min(_BLOCK_CELLS, _CHUNK_BYTES // (len(columns) * 8))
    width = max(1, cells // max(n_names, 1))
    for start in range(0, n_days, width):
        stop = min(n_days, start + width)
        if len(columns) == 1:
            out[start:stop] = residualize(y[start:stop], columns[0][start:stop])
            continue
        out[start:stop] = _joint_residual(
            y[start:stop],
            [col[start:stop] for col in columns],
        )
    return out


def _joint_residual(y: np.ndarray, columns: Sequence[np.ndarray]) -> np.ndarray:
    """一块日期上的多元截面残差。``columns`` 与 ``y`` 同形。"""
    valid = np.isfinite(y)
    for col in columns:
        valid &= np.isfinite(col)
    count = valid.sum(axis=1)
    denom = np.maximum(count, 1).astype(np.float64)
    y0 = np.where(valid, y, 0.0)
    y_mean = y0.sum(axis=1) / denom
    yc = np.where(valid, y - y_mean[:, None], 0.0)
    y_energy = np.sum(yc * yc, axis=1)

    n_days, n_names = y.shape
    k = len(columns)
    z = np.zeros((n_days, k, n_names), dtype=np.float64)
    for index, col in enumerate(columns):
        x0 = np.where(valid, col, 0.0)
        mean = x0.sum(axis=1) / denom
        dev = np.where(valid, col - mean[:, None], 0.0)
        std = np.sqrt((dev * dev).sum(axis=1) / denom)
        scale = np.maximum(np.abs(x0).sum(axis=1) / denom, 1.0)
        keep = std > _FLAT_STD * scale
        safe = np.where(keep, std, 1.0)
        z[:, index, :] = np.where(keep[:, None], dev / safe[:, None], 0.0)

    gram = np.matmul(z, np.transpose(z, (0, 2, 1)))
    rhs = np.matmul(z, yc[:, :, None])[:, :, 0]
    beta = _betas_from_gram(gram, rhs)
    fitted = np.matmul(beta[:, None, :], z)[:, 0, :]
    resid = np.where(valid, yc - fitted, np.nan)
    resid_energy = np.sum(np.where(np.isfinite(resid), resid * resid, 0.0), axis=1)
    flat = (count >= 3) & (resid_energy <= _REL_ENERGY * y_energy + 1e-18)
    resid[flat, :] = np.nan
    resid[count < 3, :] = np.nan
    return resid


def _betas_from_gram(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """解标准化自变量的系数。相对最大奇异值过小的方向系数记为 0。"""
    u, singular, vt = np.linalg.svd(gram, full_matrices=False)
    limit = np.maximum(singular.max(axis=1, keepdims=True), 1e-18) * _PINV_RCOND
    inv = np.divide(1.0, singular, out=np.zeros_like(singular), where=singular > limit)
    coef = np.einsum("tji,tj->ti", u, rhs) * inv
    return np.einsum("tji,tj->ti", vt, coef)


def usable_factor(factor: np.ndarray) -> np.ndarray:
    """截面没有足够波动的日期整行记为缺失。"""
    out = np.array(np.asarray(factor, dtype=np.float64), copy=True)
    if out.ndim != 2:
        raise ValueError("因子面板必须是 (日期, 股票)")
    finite = np.isfinite(out)
    count = finite.sum(axis=1)
    filled = np.where(finite, out, 0.0)
    denom = np.maximum(count, 1).astype(np.float64)
    scale = np.maximum(np.abs(filled).sum(axis=1) / denom, 1.0)
    mean = filled.sum(axis=1) / denom
    dev = np.where(finite, out - mean[:, None], 0.0)
    std = np.sqrt((dev * dev).sum(axis=1) / denom)
    out[~finite] = np.nan
    out[(count < 3) | (std <= _FLAT_STD * scale), :] = np.nan
    return out


def _blocks(factor: np.ndarray):
    """每块额外带上前一日，计算跨块换手时不收第二次首日买入费。"""
    if factor.ndim != 2:
        raise ValueError("因子面板必须是 (日期, 股票)")
    width = max(1, _BLOCK_CELLS // max(factor.shape[1], 1))
    for start in range(0, len(factor), width):
        stop = min(start + width, len(factor))
        prev = max(0, start - 1)
        yield slice(prev, stop), slice(start - prev, None), slice(start, stop)


def long_book(
    factor: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    cost_bps: float,
    buy_rate: float,
) -> LongBook:
    """最高分位组的毛收益、换手和费后收益。截面无波动的日期不进顶组。"""
    factor = np.asarray(factor)
    forward = _as_forward(factor, forward)
    out = LongBook(np.empty(len(factor)), np.empty(len(factor)), np.empty(len(factor)))
    for part, keep, target in _blocks(factor):
        book = _long_block(factor[part], forward[part], n_quantiles, min_per_bin, cost_bps, buy_rate)
        out.gross[target] = book.gross[keep]
        out.turnover[target] = book.turnover[keep]
        out.net[target] = book.net[keep]
    return out


def _long_block(factor, forward, n_quantiles, min_per_bin, cost_bps, buy_rate) -> LongBook:
    values = usable_factor(factor)
    labels = daily_quantiles(values, n_quantiles)
    fwd = _as_forward(values, forward)
    top = labels == int(n_quantiles)
    selected = top & np.isfinite(fwd)
    count = selected.sum(axis=1)
    gross = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(
        np.where(selected, fwd, 0.0).sum(axis=1),
        count,
        out=gross,
        where=count >= int(min_per_bin),
    )
    total = top.sum(axis=1)
    turnover = np.full(values.shape[0], np.nan, dtype=np.float64)
    if values.shape[0] > 1:
        overlap = np.logical_and(top[1:], top[:-1]).sum(axis=1)
        later_total = total[1:]
        ok = later_total > 0
        ratio = np.full(later_total.shape, np.nan, dtype=np.float64)
        np.divide(overlap, later_total, out=ratio, where=ok)
        turnover[1:] = np.where(ok, 1.0 - ratio, np.nan)
    net = np.full(values.shape[0], np.nan, dtype=np.float64)
    if values.shape[0] and np.isfinite(gross[0]):
        net[0] = float(gross[0] - buy_rate)
    cost = float(cost_bps) / 10_000.0
    later = np.isfinite(gross) & np.isfinite(turnover)
    net[later] = gross[later] - turnover[later] * cost
    return LongBook(gross=gross, turnover=turnover, net=net)


def cost_adjusted_forward(
    factor: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    cost_bps: float,
    buy_rate: float,
) -> np.ndarray:
    """把顶组实施成本从对应股票的远期收益里扣除。组人数不足时当天不扣。"""
    values = usable_factor(factor)
    labels = daily_quantiles(values, n_quantiles)
    return _apply_top_cost(
        _as_forward(values, forward),
        labels,
        n_quantiles=int(n_quantiles),
        min_per_bin=int(min_per_bin),
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )


def daily_rank_ic(factor: np.ndarray, forward: np.ndarray, *, min_obs: int) -> np.ndarray:
    """逐日截面 RankIC，排名口径与评估模块一致。"""
    values = np.asarray(factor, dtype=np.float64)
    fwd = _as_forward(values, forward)
    if values.ndim != 2:
        raise ValueError("因子面板必须是 (日期, 股票)")
    least = int(min_obs)
    factor_ranks, factor_counts = _ordinal_ranks(values)
    factor_ranks[factor_counts < 2, :] = np.nan
    return_ranks, return_counts = _average_ranks(fwd)
    return_ranks[return_counts < least, :] = np.nan
    return _row_pearson(factor_ranks, return_ranks, min_obs=least)


def after_cost_rank_ic(
    factor: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    min_obs: int,
    cost_bps: float,
    buy_rate: float,
) -> np.ndarray:
    """残差（或原始因子）相对扣费后远期收益的逐日 RankIC。"""
    factor = np.asarray(factor)
    forward = _as_forward(factor, forward)
    series = np.full(len(factor), np.nan)
    for part, keep, target in _blocks(factor):
        values = usable_factor(factor[part])
        if not np.isfinite(values).any():
            continue
        ranks, counts = _ordinal_ranks(values)
        series[target] = _ic_from_ranks(
            ranks, counts, forward[part], n_quantiles=n_quantiles,
            min_per_bin=min_per_bin, min_obs=min_obs, cost_bps=cost_bps, buy_rate=buy_rate,
        )[keep]
    return series


def both_after_cost_means(
    factor: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    min_obs: int,
    min_days: int,
    ic_min: float,
    cost_bps: float,
    buy_rate: float,
    icir_min: Optional[float] = None,
) -> tuple[tuple[bool, float], tuple[bool, float]]:
    """顺序秩有并列时，直接反转名次与对负因子重新排名的结果不同。"""
    params = dict(
        n_quantiles=n_quantiles, min_per_bin=min_per_bin, min_obs=min_obs,
        min_days=min_days, ic_min=ic_min, icir_min=icir_min, cost_bps=cost_bps, buy_rate=buy_rate,
    )
    positive = has_after_cost_ic(factor, forward, **params)
    negative = has_after_cost_ic(-np.asarray(factor), forward, **params)
    return positive, negative


def has_after_cost_ic(
    factor: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    min_obs: int,
    min_days: int,
    ic_min: float,
    cost_bps: float,
    buy_rate: float,
    icir_min: Optional[float] = None,
) -> tuple[bool, float]:
    """日均费后 RankIC 严格高于门槛，且有效天数够，才算仍有费后 IC。

    ``icir_min`` 给出时，还要求 ICIR 严格高于该值。
    """
    series = after_cost_rank_ic(
        factor,
        forward,
        n_quantiles=n_quantiles,
        min_per_bin=min_per_bin,
        min_obs=min_obs,
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    return _judge_ic(series, min_days=min_days, ic_min=ic_min, icir_min=icir_min)


def daily_ic_icir(series: np.ndarray) -> float:
    """ICIR = mean(IC) / std(IC, ddof=1)。

    有效样本少于 2 天时为缺失。IC 几乎不变且均值明显为正时记为 +inf，
    明显为负时记为 -inf。
    """
    clean = np.asarray(series, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if int(clean.size) < 2:
        return float("nan")
    mean = float(clean.mean())
    std = float(clean.std(ddof=1))
    if not np.isfinite(std) or std <= 1e-12:
        if mean > 1e-12:
            return float("inf")
        if mean < -1e-12:
            return float("-inf")
        return float("nan")
    return mean / std


def _judge_ic(
    series: np.ndarray,
    *,
    min_days: int,
    ic_min: float,
    icir_min: Optional[float] = None,
) -> tuple[bool, float]:
    clean = series[np.isfinite(series)]
    if int(clean.size) < int(min_days):
        return False, float("nan")
    mean = float(clean.mean())
    ok = mean > float(ic_min)
    if ok and icir_min is not None:
        ok = bool(daily_ic_icir(clean) > float(icir_min))
    return ok, mean


def _ic_from_ranks(
    ranks: np.ndarray,
    counts: np.ndarray,
    forward: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    min_obs: int,
    cost_bps: float,
    buy_rate: float,
) -> np.ndarray:
    labels = _labels_from_ranks(ranks, counts, int(n_quantiles))
    adjusted = _apply_top_cost(
        forward,
        labels,
        n_quantiles=int(n_quantiles),
        min_per_bin=int(min_per_bin),
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    return _pearson_from_ranks(ranks, counts, adjusted, min_obs=int(min_obs))


def _labels_from_ranks(ranks: np.ndarray, counts: np.ndarray, groups: int) -> np.ndarray:
    labels = np.zeros(ranks.shape, dtype=np.int32)
    enough = counts >= int(groups)
    if not np.any(enough):
        return labels
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.ceil(ranks / counts[:, None] * int(groups))
    bins = np.where(np.isfinite(ranks), raw, 0.0)
    np.clip(bins, 0, int(groups), out=bins)
    labels = bins.astype(np.int32)
    labels[~enough, :] = 0
    return labels


def _apply_top_cost(
    forward: np.ndarray,
    labels: np.ndarray,
    *,
    n_quantiles: int,
    min_per_bin: int,
    cost_bps: float,
    buy_rate: float,
) -> np.ndarray:
    out = np.array(forward, dtype=np.float64, copy=True)
    top = labels == int(n_quantiles)
    if top.shape[0] == 0:
        return out
    enough = top.sum(axis=1) >= int(min_per_bin)
    cost = float(cost_bps) / 10_000.0
    if bool(enough[0]):
        out[0, top[0]] = out[0, top[0]] - float(buy_rate)
    if top.shape[0] > 1:
        entered = np.zeros_like(top)
        entered[1:] = top[1:] & ~top[:-1]
        out[entered & enough[:, None]] -= cost
    return out


def _pearson_from_ranks(
    factor_ranks: np.ndarray,
    factor_counts: np.ndarray,
    forward: np.ndarray,
    *,
    min_obs: int,
) -> np.ndarray:
    ranks = np.array(factor_ranks, dtype=np.float64, copy=True)
    ranks[factor_counts < 2, :] = np.nan
    return_ranks, return_counts = _average_ranks(forward)
    return_ranks[return_counts < int(min_obs), :] = np.nan
    return _row_pearson(ranks, return_ranks, min_obs=int(min_obs))


def _as_forward(factor: np.ndarray, forward: np.ndarray) -> np.ndarray:
    fwd = np.asarray(forward, dtype=np.float64)
    if fwd.shape != factor.shape:
        raise ValueError(f"远期收益形状 {fwd.shape} 与因子 {factor.shape} 不一致")
    return fwd


def _ordinal_ranks(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """复用评估的顺序秩，以免缺失值填充后排序改变并列股票顺序。"""
    data = np.asarray(values, dtype=np.float64)
    if np.isinf(data).any():
        data = np.where(np.isfinite(data), data, np.nan)
    return rank_cols_ordinal(data.T).T, np.isfinite(data).sum(axis=1)


def _average_ranks(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """平均秩，从 1 开始。非有限值不参与，并列取起止顺序秩的平均。"""
    data = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(data)
    counts = finite.sum(axis=1)
    order = np.argsort(np.where(finite, data, np.inf), axis=1, kind="quicksort")
    ordered_values = np.take_along_axis(np.where(finite, data, np.inf), order, axis=1)
    width = data.shape[1]
    slots = np.arange(width)
    valid = slots[None, :] < counts[:, None]
    same_prev = np.zeros(valid.shape, dtype=bool)
    same_prev[:, 1:] = valid[:, 1:] & (ordered_values[:, 1:] == ordered_values[:, :-1])
    is_start = valid & ~same_prev
    start = np.maximum.accumulate(np.where(is_start, slots, 0), axis=1)
    same_next = np.zeros(valid.shape, dtype=bool)
    same_next[:, :-1] = valid[:, :-1] & valid[:, 1:] & (ordered_values[:, :-1] == ordered_values[:, 1:])
    is_end = valid & ~same_next
    end = np.minimum.accumulate(np.where(is_end, slots, width)[:, ::-1], axis=1)[:, ::-1]
    ordered = np.where(valid, (start + end) / 2.0 + 1.0, np.nan)
    ranks = np.full(data.shape, np.nan, dtype=np.float64)
    np.put_along_axis(ranks, order, ordered, axis=1)
    return ranks, counts


def _row_pearson(left: np.ndarray, right: np.ndarray, *, min_obs: int) -> np.ndarray:
    """每一行做一次 Pearson，有效样本不足的日期为缺失。"""
    valid = np.isfinite(left) & np.isfinite(right)
    count = valid.sum(axis=1)
    left_filled = np.where(valid, left, 0.0)
    right_filled = np.where(valid, right, 0.0)
    denom = np.maximum(count, 1).astype(np.float64)
    left_mean = left_filled.sum(axis=1) / denom
    right_mean = right_filled.sum(axis=1) / denom
    left_center = np.where(valid, left - left_mean[:, None], 0.0)
    right_center = np.where(valid, right - right_mean[:, None], 0.0)
    cov = (left_center * right_center).sum(axis=1)
    den = np.sqrt((left_center * left_center).sum(axis=1) * (right_center * right_center).sum(axis=1))
    out = np.full(left.shape[0], np.nan, dtype=np.float64)
    ok = (count >= int(min_obs)) & (den > 1e-15)
    np.divide(cov, den, out=out, where=ok)
    return out
