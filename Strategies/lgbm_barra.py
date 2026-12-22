#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barra 标签 + 滚动 LightGBM 排序（多头）。

用法：--strategy lgbm_barra --factor a,b,c
因子名前加 '-' 表示取负。

--label：
  resid  持有期收益对当日 X_T 做市值 WLS 的残差，再 2.5σ 截尾+截面 z（默认）
  raw    持有期收益
  util   U = r_{t→t+H} − λ · σ²_barra(t) · H
  sharpe r_{t→t+H} / σ_barra(t)
  style  风格收割 x_t' f̂_t · H

resid 不把 X_T 喂进树。--resid-x 才把因子也对 X_T 残差化（这组旧因子上会把信号洗没）。

每 --refit 个交易日重训一次，同一模型沿用到下次重训；调仓日只用冻结模型打分。

--neutral 是组合层再对树分回归取残差，和 resid 标签不是一回事；resid 时不要开。
--harvest / --pos-style 会把风格加回组合，resid 时默认不要开。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from Strategies._rank_sampling import RankOptions
from StrategyEngine.allocators.trade_gate import EconomicGate, buffered_picks
import trading_costs
from Strategies._barra_industry import ExposureRows, IndustryHistory
from RiskModel.regression import Design
from threadpoolctl import threadpool_limits

from DataStore.returns import ENTRY_LAG, price_return
import pandas as pd

from FactorEvaluates.exposure_engine import (
    NLSIZE_NAME,
    RAW_STYLE_NAMES,
    SIZE_NAME,
    ExposureEngine,
    _jq_standardize,
    _residualize_on_one,
    _winsorize_sigma_rows,
)
from FactorEvaluates.industry_panel import load_l1_code_panel
from DataStore import MarketPanelLoader
from StrategyEngine.allocators import Allocator, EqualWeight
from StrategyEngine.context import DayContext
from StrategyEngine.holdings import TargetHoldings
from StrategyEngine.strategy import Strategy, cli_field, n_field, rebalance_field
from Strategies._factor_combo import (
    FactorLeg,
    cross_section_z,
    parse_factor_list,
    top_indices,
)
from Strategies.lgbm import (
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    DEFAULT_MIN_ROWS,
    DEFAULT_N,
    DEFAULT_REFIT,
    MAX_GROUP,
    MAX_GROUPS,
    MIN_GROUPS,
    N_GRADES,
    _cap_group,
    _day_stride,
    _fit_ranker,
    _score_model,
    _try_lightgbm,
)
from Strategies.rebalance_schedule import RebalanceGate, RebalanceSpec, parse_rebalance, spec_from_cli

logger = logging.getLogger("Strategies.lgbm_barra")

DEFAULT_LABEL = "resid"
DEFAULT_BLEND = 1.0
DEFAULT_SMOOTH = 0.8
DEFAULT_VOL_WINDOW = 60
DEFAULT_BARRA_LAMBDA = 2.0
DEFAULT_HARVEST = 0.0
MIN_RESID_OBS = 40
WINSOR_SIGMA = 2.5
VOL_FLOOR = 0.008
LABELS = frozenset({"resid", "raw", "util", "sharpe", "style"})



@dataclass
class _BarraBook:
    label: np.ndarray
    harvest: np.ndarray
    expo: np.ndarray
    xt: np.ndarray | ExposureRows
    weights: np.ndarray
    style_k: int


def _window2(panel: np.ndarray, t: int, need: int) -> np.ndarray:
    arr = np.asarray(panel)
    t1 = int(t) + 1
    t0 = max(0, t1 - int(need))
    sl = arr[t0:t1]
    if sl.shape[0] == int(need):
        return sl
    pad_shape = (int(need) - sl.shape[0],) + sl.shape[1:]
    pad = np.full(pad_shape, np.nan, dtype=np.float64)
    return np.concatenate([pad, sl], axis=0)


def _wls_fit(
    y: np.ndarray, x: np.ndarray, w: np.ndarray, min_obs: int
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    resid = np.full(y.shape, np.nan, dtype=np.float64)
    beta = np.full(int(x.shape[1]) + 1, np.nan, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0) & np.all(np.isfinite(x), axis=1)
    n = int(ok.sum())
    k = int(x.shape[1]) + 1
    if n < max(int(min_obs), k + 5):
        return resid, beta
    yy = y[ok]
    mu = float(yy.mean())
    sd = float(yy.std(ddof=0))
    if sd > 1e-12:
        yy = np.clip(yy, mu - WINSOR_SIGMA * sd, mu + WINSOR_SIGMA * sd)
    xx = np.column_stack([np.ones(n, dtype=np.float64), x[ok]])
    sw = np.sqrt(w[ok])
    try:
        coef, *_ = np.linalg.lstsq(xx * sw[:, None], yy * sw, rcond=None)
    except np.linalg.LinAlgError:
        return resid, beta
    beta[: coef.size] = coef
    resid[ok] = yy - xx @ coef
    return resid, beta


def _active_design(x: np.ndarray, style_k: int) -> np.ndarray:
    """风格列保留。行业列里整列还没有观测的去掉，不把以后才出现的行业放进回归。"""
    row = np.asarray(x, dtype=np.float64)
    k = max(0, min(int(style_k), int(row.shape[1])))
    if k >= row.shape[1]:
        return row[:, :k] if k else row[:, :0]
    ind = row[:, k:]
    keep = np.isfinite(ind).any(axis=0)
    if not np.any(keep):
        return row[:, :k]
    return np.concatenate([row[:, :k], ind[:, keep]], axis=1)


def _causal_industry_block(codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """行业哑变量。参照行业和列只由截至当天的成分计数决定。

    尚未出现的行业、以及当天的参照行业，整列为空，回归时剔除。
    返回 (日期, 股票, 行业数)；行业数为整段里出现过的个数，多出来的列在出现前是空的。
    """
    grid = np.asarray(codes, dtype=object)
    use = np.asarray(mask, dtype=bool)
    if grid.shape != use.shape:
        raise ValueError(f"行业代码 {grid.shape} 与 mask {use.shape} 不一致")
    n_dates, n_stocks = grid.shape
    flat = pd.Series(np.where(use, grid, None).reshape(-1), dtype=object)
    ids, _uniques = pd.factorize(flat, use_na_sentinel=True)
    ids = np.asarray(ids, dtype=np.int32).reshape(n_dates, n_stocks)
    n_ind = int(ids.max()) + 1 if np.any(ids >= 0) else 0
    out = np.full((n_dates, n_stocks, n_ind), np.nan, dtype=np.float64)
    if n_ind == 0:
        return out
    counts = np.zeros(n_ind, dtype=np.int64)
    for t in range(n_dates):
        row = ids[t]
        valid = row >= 0
        if np.any(valid):
            counts += np.bincount(row[valid], minlength=n_ind)
        seen = np.flatnonzero(counts > 0)
        if seen.size == 0:
            continue
        ref = int(seen[int(np.argmax(counts[seen]))])
        active = seen[seen != ref]
        if active.size == 0:
            continue
        block = np.full((n_stocks, active.size), np.nan, dtype=np.float64)
        block[valid] = (row[valid, None] == active[None, :]).astype(np.float64)
        out[t][:, active] = block
    return out


def _residualize_panel(
    y_panel: np.ndarray,
    expo: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    min_obs: int,
    style_k: int,
) -> np.ndarray:
    """每天把一列因子对当日已可见的 X_T 做市值 WLS，返回残差面板。"""
    y = np.asarray(y_panel, dtype=np.float64)
    x = np.asarray(expo, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    out = np.full(y.shape, np.nan, dtype=np.float64)
    for t in range(int(y.shape[0])):
        design = _active_design(x[t], style_k)
        floor = max(int(min_obs), int(design.shape[1]) + 6)
        if int(m[t].sum()) < floor:
            continue
        out[t], _ = _wls_fit(y[t], design, w[t], floor)
    return out


def residual_factor_panel(store, book: _BarraBook, name: str) -> np.ndarray:
    """因子对 X_T 的残差。缓存随可见日期延长，只补新行。"""
    bag = getattr(store, "_lgbm_barra_xresid", None)
    if bag is None:
        bag = {}
        setattr(store, "_lgbm_barra_xresid", bag)
    raw = store.panel_for(name)
    n = min(len(raw), book.xt.shape[0], len(store.mask))
    cached, start = bag.get(name, (None, 0))
    if cached is None or cached.shape[1] != raw.shape[1]:
        start = 0
        cached = np.empty((n, raw.shape[1]), dtype=np.float64)
    elif n <= start:
        return cached[:n]
    elif n > len(cached):
        larger = np.empty((max(n, len(cached) * 3 // 2), raw.shape[1]), dtype=np.float64)
        larger[:start] = cached[:start]
        cached = larger
    with threadpool_limits(limits=1, user_api="blas"):
        if isinstance(book.xt, ExposureRows):
            days = book.xt.days
            for t in range(start, n):
                cached[t], _ = _fit_cross_section(
                    np.asarray(raw[t], dtype=np.float64), book.expo[t], book.weights[t],
                    days[t] if days is not None else None,
                )
        else:
            cached[start:n] = _residualize_panel(
                raw[start:n], book.xt[start:n], book.weights[start:n],
                store.mask[start:n], MIN_RESID_OBS, book.style_k,
            )
    bag[name] = cached, n
    return cached[:n]


def _holding_specific(resid_1d: np.ndarray, horizon: int) -> np.ndarray:
    """label[t] = sum(u[t:t+H])，至少要有 80% 交易日有残差。"""
    u = np.asarray(resid_1d, dtype=np.float64)
    n_dates, n_stocks = u.shape
    h = max(1, int(horizon))
    out = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    valid = np.isfinite(u)
    filled = np.where(valid, u, 0.0)
    pad = np.zeros((1, n_stocks), dtype=np.float64)
    c1 = np.vstack([pad, np.cumsum(filled, axis=0)])
    c0 = np.vstack([pad, np.cumsum(valid.astype(np.float64), axis=0)])
    need_n = max(1, int(np.ceil(h * 0.8)))
    width = n_dates + 1 - h
    if width <= 0:
        return out
    total = c1[h:] - c1[:-h]
    count = c0[h:] - c0[:-h]
    take = min(int(total.shape[0]), n_dates)
    out[:take] = np.where(count[:take] >= float(need_n), total[:take], np.nan)
    return out


def _cs_winsor_z(
    values: np.ndarray, mask: np.ndarray, sigma: float = WINSOR_SIGMA
) -> np.ndarray:
    """截面 2.5σ 截尾后再等权 z-score。"""
    out = np.full(np.asarray(values).shape, np.nan, dtype=np.float64)
    raw = np.asarray(values, dtype=np.float64)
    sel = np.asarray(mask, dtype=bool) & np.isfinite(raw)
    n = int(sel.sum())
    if n < 2:
        if n == 1:
            out[sel] = 0.0
        return out
    x = raw[sel]
    mu = float(x.mean())
    sd = float(x.std(ddof=0))
    if sd < 1e-12:
        out[sel] = 0.0
        return out
    x = np.clip(x, mu - float(sigma) * sd, mu + float(sigma) * sd)
    mu2 = float(x.mean())
    sd2 = float(x.std(ddof=0))
    if sd2 < 1e-12:
        out[sel] = 0.0
    else:
        out[sel] = (x - mu2) / sd2
    return out


def _equal_winsor_z(
    panels: Sequence[np.ndarray], signs: Sequence[float], universe: np.ndarray
) -> np.ndarray:
    if not panels:
        return np.full(universe.shape, np.nan, dtype=np.float64)
    zs = [
        _cs_winsor_z(np.asarray(panel, dtype=np.float64) * float(sign), universe)
        for panel, sign in zip(panels, signs)
    ]
    stacked = np.vstack(zs)
    count = np.sum(np.isfinite(stacked), axis=0)
    total = np.nansum(np.where(np.isfinite(stacked), stacked, 0.0), axis=0)
    score = np.full(universe.shape, np.nan, dtype=np.float64)
    ok = count > 0
    score[ok] = total[ok] / count[ok]
    return score


def _shrink_cov(sample: np.ndarray, n_obs: int) -> np.ndarray:
    s = np.asarray(sample, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        return s
    diag = np.diag(np.diag(s))
    alpha = float(min(0.85, max(0.2, s.shape[0] / max(int(n_obs), 1))))
    return (1.0 - alpha) * s + alpha * diag


def _rolling_nanmean(arr: np.ndarray, window: int, min_obs: int = 20) -> np.ndarray:
    """out[t] = nanmean(arr[t-window:t])，只用 t 之前的样本。"""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("rolling nanmean 需要二维数组")
    n_dates, n_col = x.shape
    win = max(1, int(window))
    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    c1 = np.cumsum(filled, axis=0)
    cnt = np.cumsum(valid.astype(np.float64), axis=0)
    pad = np.zeros((1, n_col), dtype=np.float64)
    c1p = np.vstack([pad, c1])
    n1 = np.vstack([pad, cnt])
    idx = np.arange(n_dates)
    lo = np.maximum(idx - win, 0)
    s1 = c1p[idx] - c1p[lo]
    n = n1[idx] - n1[lo]
    out = np.full((n_dates, n_col), np.nan, dtype=np.float64)
    ok = n >= float(min_obs)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = s1[ok] / n[ok]
    return out


def _style_harvest(
    x_style: np.ndarray, factor_ret: np.ndarray, window: int, horizon: int
) -> np.ndarray:
    """x_t' f̂_t · H；f̂ 只用 t 之前的风格收益。"""
    fhat = _rolling_nanmean(factor_ret, window, min_obs=20)
    xf = np.einsum("nsk,nk->ns", x_style, fhat)
    ok = np.all(np.isfinite(x_style), axis=2) & np.all(np.isfinite(fhat), axis=1)[:, None]
    return np.where(ok, xf * float(horizon), np.nan)


def _residualize_score(y: np.ndarray, x: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """等权 OLS：y = a + Xb + e，返回 e。X 为当日完整 X_T。样本不足则保持原分。"""
    out = np.asarray(y, dtype=np.float64).copy()
    xx = np.asarray(x, dtype=np.float64)
    if xx.ndim == 1:
        xx = xx[:, None]
    uni = np.asarray(universe, dtype=bool)
    ok = uni & np.isfinite(out) & np.all(np.isfinite(xx), axis=1)
    n = int(ok.sum())
    k = int(xx.shape[1])
    if n < max(k + 8, 40):
        return out
    raw = out[ok]
    mu = float(raw.mean())
    sd = float(raw.std(ddof=0))
    yy = raw
    if sd > 1e-12:
        yy = np.clip(raw, mu - WINSOR_SIGMA * sd, mu + WINSOR_SIGMA * sd)
    design = np.column_stack([np.ones(n, dtype=np.float64), xx[ok]])
    try:
        coef, *_ = np.linalg.lstsq(design, yy, rcond=None)
    except np.linalg.LinAlgError:
        return out
    fitted = design @ coef
    out[ok] = raw - fitted
    sst = float(np.dot(yy - yy.mean(), yy - yy.mean()))
    sse = float(np.dot(yy - fitted, yy - fitted))
    r2 = 1.0 - sse / sst if sst > 1e-18 else np.nan
    logger.info("lgbm_barra 中性化 R²=%.3f n=%s k=%s", r2, n, k)
    return out


def _mix_harvest(tree: np.ndarray, harvest: np.ndarray, universe: np.ndarray, weight: float) -> np.ndarray:
    """截面 z(树分) 与 z(x'f̂) 加权。缺收割时保持树分。"""
    w = float(np.clip(weight, 0.0, 1.0))
    out = np.asarray(tree, dtype=np.float64).copy()
    if w <= 0:
        return out
    uni = np.asarray(universe, dtype=bool)
    tz = cross_section_z(out, uni & np.isfinite(out))
    hz = cross_section_z(np.asarray(harvest, dtype=np.float64), uni & np.isfinite(harvest))
    both = np.isfinite(tz) & np.isfinite(hz)
    out[both] = (1.0 - w) * tz[both] + w * hz[both]
    only_h = np.isfinite(hz) & ~np.isfinite(tz)
    out[only_h] = hz[only_h]
    return out


def _rolling_nanstd(arr: np.ndarray, window: int, min_obs: int = 20) -> np.ndarray:
    """spec[t] = nanstd(arr[t-window:t])，只用 t 之前的样本。"""
    x = np.asarray(arr, dtype=np.float64)
    n_dates, n_stocks = x.shape
    win = max(1, int(window))
    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    c1 = np.cumsum(filled, axis=0)
    c2 = np.cumsum(filled * filled, axis=0)
    cnt = np.cumsum(valid.astype(np.float64), axis=0)
    pad = np.zeros((1, n_stocks), dtype=np.float64)
    c1p = np.vstack([pad, c1])
    c2p = np.vstack([pad, c2])
    n1 = np.vstack([pad, cnt])
    idx = np.arange(n_dates)
    lo = np.maximum(idx - win, 0)
    s1 = c1p[idx] - c1p[lo]
    s2 = c2p[idx] - c2p[lo]
    n = n1[idx] - n1[lo]
    out = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    ok = n >= float(min_obs)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / np.maximum(n - 1.0, 1.0)
    out[ok] = np.sqrt(np.maximum(var[ok], 0.0))
    return out


def _frames(store, names: Sequence[str]) -> Dict[str, pd.DataFrame]:
    dates = pd.Index([str(d) for d in store.dates])
    symbols = pd.Index([str(s) for s in store.symbols])
    out: Dict[str, pd.DataFrame] = {}
    for name in names:
        try:
            arr = np.asarray(store.panel_for(name), dtype=np.float64)
        except KeyError:
            continue
        if arr.shape != (len(dates), len(symbols)):
            continue
        out[str(name)] = pd.DataFrame(arr, index=dates, columns=symbols)
    return out


def _adjusted_prices(store, field, rows):
    px = store.panel_for(field)[rows]
    adj = getattr(store, "market", {}).get("adj_factor")
    if adj is None:
        return px
    scale = adj[rows]
    return px * np.where(scale > 0, scale, np.nan)


def _write_return(dst, store, field, lo, hi, lag, offset=0):
    """Only adjust the newly matured rows in the visible prefix."""
    if hi <= lo:
        return
    entry = _adjusted_prices(store, field, slice(lo + offset, hi + offset))
    exit_px = _adjusted_prices(store, field, slice(lo + offset + lag, hi + offset + lag))
    dst[lo:hi] = price_return(entry, exit_px, clip=field == "open")


def _build_book(
    store, horizon: int, vol_window: int, label: str, barra_lambda: float
) -> _BarraBook:
    raw = _frames(store, RAW_STYLE_NAMES)
    if SIZE_NAME not in raw:
        raise ValueError("lgbm_barra 缺少 style_size，无法组 Barra 暴露（需已入库 CNE5 风格因子）")
    dates = pd.Index([str(d) for d in store.dates])
    symbols = pd.Index([str(s) for s in store.symbols])
    mask = pd.DataFrame(np.asarray(store.mask, dtype=bool), index=dates, columns=symbols)
    try:
        industry, _labels = load_l1_code_panel(MarketPanelLoader().storage, dates, symbols)
        if industry is None or industry.empty:
            industry = None
            logger.warning("lgbm_barra 无申万一级，仅对风格回归")
    except Exception:
        logger.exception("lgbm_barra 加载行业失败，仅对风格回归")
        industry = None

    logger.info("lgbm_barra 组装 Barra 暴露 %s 日 × %s 只", len(dates), len(symbols))
    expo_mat = ExposureEngine().build(raw, mask)
    names = [n for n in expo_mat.names if n in expo_mat.panels]
    cols = [
        np.asarray(expo_mat.panels[n].to_numpy(dtype=np.float64, copy=False))
        for n in names
    ]
    if not cols:
        raise ValueError("lgbm_barra 暴露矩阵为空")
    style = np.stack(cols, axis=2)
    style_k = int(style.shape[2])
    if industry is not None:
        ind = _causal_industry_block(industry.to_numpy(dtype=object), mask.to_numpy(dtype=bool))
        expo = np.concatenate([style, ind], axis=2) if ind.shape[2] else style
        logger.info(
            "lgbm_barra 行业哑变量按截至当日的成分计数选取参照，行业列 %s",
            int(ind.shape[2]),
        )
    else:
        expo = style
    weights = np.asarray(expo_mat.weights.to_numpy(dtype=np.float64), dtype=np.float64)
    mask_arr = np.asarray(store.mask, dtype=bool)
    n_dates, n_stocks, _n_k = expo.shape
    h = int(horizon)
    fwd = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    daily = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    _write_return(daily, store, "close", 0, n_dates - 1, 1)
    _write_return(fwd, store, "open", 0, n_dates - h - ENTRY_LAG, h, ENTRY_LAG)
    resid_1d = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    factor_ret = np.full((n_dates, style_k), np.nan, dtype=np.float64)
    for t in range(n_dates):
        design = _active_design(expo[t], style_k)
        floor = max(MIN_RESID_OBS, int(design.shape[1]) + 6)
        if int(mask_arr[t].sum()) < floor or not np.isfinite(daily[t]).any():
            continue
        resid, beta = _wls_fit(daily[t], design, weights[t], floor)
        resid_1d[t] = resid
        if beta.size > 1:
            take = min(style_k, beta.size - 1)
            factor_ret[t, :take] = beta[1 : 1 + take]

    win = max(20, int(vol_window))
    x_style = expo[:, :, :style_k]
    harvest = _style_harvest(x_style, factor_ret, win, h)
    if label == "style":
        logger.info("lgbm_barra 标签=风格收割 x'f̂·H window=%s", win)
        return _BarraBook(
            label=harvest,
            harvest=harvest,
            expo=x_style,
            xt=expo,
            weights=weights,
            style_k=style_k,
        )
    if label == "resid":
        resid_h = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
        for t in range(n_dates):
            design = _active_design(expo[t], style_k)
            floor = max(MIN_RESID_OBS, int(design.shape[1]) + 6)
            if int(mask_arr[t].sum()) < floor or not np.isfinite(fwd[t]).any():
                continue
            resid_h[t], _ = _wls_fit(fwd[t], design, weights[t], floor)
        logger.info("lgbm_barra 标签=持有期特异收益 residual(r, X_T) H=%s", h)
        return _BarraBook(
            label=resid_h,
            harvest=harvest,
            expo=x_style,
            xt=expo,
            weights=weights,
            style_k=style_k,
        )
    if label == "raw":
        logger.info("lgbm_barra 标签=持有期收益 window=%s", win)
        return _BarraBook(
            label=fwd,
            harvest=harvest,
            expo=x_style,
            xt=expo,
            weights=weights,
            style_k=style_k,
        )

    spec = _rolling_nanstd(resid_1d, win, min_obs=20)
    spec = np.where(np.isfinite(spec) & (spec >= VOL_FLOOR), spec, VOL_FLOOR)
    tot_var = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    for t in range(n_dates):
        a = max(0, t - win)
        block = factor_ret[a:t]
        okf = np.isfinite(block).all(axis=1)
        if int(okf.sum()) < 20:
            continue
        sample = np.cov(block[okf], rowvar=False)
        if np.ndim(sample) == 0:
            sample = np.array([[float(sample)]], dtype=np.float64)
        cov = _shrink_cov(sample, int(okf.sum()))
        x = x_style[t]
        finite = np.all(np.isfinite(x), axis=1)
        if not finite.any():
            continue
        xt = x[finite]
        sys = np.einsum("nk,kl,nl->n", xt, cov, xt)
        tot_var[t, finite] = np.maximum(sys, 0.0) + np.square(spec[t, finite])

    h_var = tot_var * float(h)
    if label == "sharpe":
        with np.errstate(invalid="ignore", divide="ignore"):
            label_arr = fwd / np.sqrt(np.maximum(h_var, VOL_FLOOR**2))
        label_arr = np.where(np.isfinite(label_arr), label_arr, fwd)
        logger.info("lgbm_barra 标签=持有期收益/Barra总风险 window=%s", win)
    else:
        label_arr = fwd - float(barra_lambda) * h_var
        label_arr = np.where(np.isfinite(h_var), label_arr, fwd)
        logger.info(
            "lgbm_barra 标签=效用 r-λσ² Barra λ=%s window=%s",
            barra_lambda,
            win,
        )
    return _BarraBook(
        label=label_arr,
        harvest=harvest,
        expo=x_style,
        xt=expo,
        weights=weights,
        style_k=style_k,
    )


def _harvest_row(
    x_row: np.ndarray, factor_ret: np.ndarray, t: int, window: int, horizon: int
) -> np.ndarray:
    """x_t' f̂_t · H。f̂ 是 t 之前窗口里的列均值，和 ``_style_harvest`` 的一行相同。"""
    out = np.full(int(x_row.shape[0]), np.nan, dtype=np.float64)
    a = max(0, int(t) - int(window))
    block = np.asarray(factor_ret[a:int(t)], dtype=np.float64)
    if block.ndim != 2 or block.shape[0] == 0 or block.shape[1] == 0:
        return out
    valid = np.isfinite(block)
    count = valid.sum(axis=0).astype(np.float64)
    total = np.where(valid, block, 0.0).sum(axis=0)
    fhat = np.full(block.shape[1], np.nan, dtype=np.float64)
    okc = count >= 20.0
    fhat[okc] = total[okc] / count[okc]
    if not np.all(np.isfinite(fhat)):
        return out
    x = np.asarray(x_row[:, : block.shape[1]], dtype=np.float64)
    ok = np.all(np.isfinite(x), axis=1)
    out[ok] = x[ok] @ fhat * float(horizon)
    return out


def _style_rows(raw: Dict[str, np.ndarray], mask: np.ndarray):
    """一行截面的风格暴露，公式与 ``ExposureEngine.build`` 不含行业时相同。"""
    mask_arr = np.asarray(mask, dtype=bool)
    size = np.asarray(raw[SIZE_NAME], dtype=np.float64)
    weights = np.where(mask_arr, np.exp(size), np.nan)
    z: Dict[str, np.ndarray] = {}
    ordered = []
    for name in RAW_STYLE_NAMES:
        if name not in raw:
            continue
        arr = np.where(mask_arr, np.asarray(raw[name], dtype=np.float64), np.nan)
        arr = _winsorize_sigma_rows(arr, 2.5, min_obs=20)
        z[name] = _jq_standardize(arr, weights, min_obs=20)
        ordered.append(name)
    if SIZE_NAME not in z:
        raise ValueError("lgbm_barra 暴露矩阵为空")
    size_z = z[SIZE_NAME]
    nlsize = _residualize_on_one(size_z ** 3, size_z, weights)
    nlsize = np.where(mask_arr, nlsize, np.nan)
    z[NLSIZE_NAME] = _jq_standardize(nlsize, weights, min_obs=20)
    cols = []
    for name in ordered:
        cols.append(z[name])
        if name == SIZE_NAME:
            cols.append(z[NLSIZE_NAME])
    if not cols:
        raise ValueError("lgbm_barra 暴露矩阵为空")
    return np.stack(cols, axis=2), weights


def _industry_history(symbols):
    from FactorEvaluates.industry_panel import INDUSTRY_SRC, _read_members
    members = _read_members(MarketPanelLoader().storage, INDUSTRY_SRC, "l1")
    if members is None or members.empty:
        logger.warning("lgbm_barra 无申万一级，仅对风格回归")
        return None
    return IndustryHistory(members, symbols)


def _fit_cross_section(y, style, weights, day):
    """Keep the existing return clipping, WLS weights, sample floor and rank-deficient fallback."""
    codes = day.codes() if day is not None else None
    if codes is None:
        return _wls_fit(y, style, weights, max(MIN_RESID_OBS, style.shape[1] + 6))
    floor = max(MIN_RESID_OBS, style.shape[1] + day.count + 5)
    valid = ((codes >= 0) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
             & np.isfinite(style).all(axis=1))
    resid = np.full(len(y), np.nan)
    if int(valid.sum()) < floor:
        return resid, np.full(style.shape[1] + 1, np.nan)
    yy = y[valid]
    mu, sd = float(yy.mean()), float(yy.std(ddof=0))
    if sd > 1e-12:
        yy = np.clip(yy, mu - WINSOR_SIGMA * sd, mu + WINSOR_SIGMA * sd)
    design = Design(np.column_stack((np.ones(len(yy)), style[valid])), codes[valid], day.count - 1)
    try:
        fit = design.solve(yy, floor, weights[valid])
        if fit.valid:
            resid[valid] = yy - design.predict(fit.coefficients)
            return resid, fit.coefficients
    except np.linalg.LinAlgError:
        pass
    # The legacy path accepts the least-norm solution for collinear styles.
    dense = np.column_stack((style, day.dummies(day.count)))
    return _wls_fit(y, _active_design(dense, style.shape[1]), weights, floor)


class SpecificLabels:
    """Compute only matured dates that the ranker will consume. Cache one lookback."""

    def __init__(self, store):
        self.industry = _industry_history(store.symbols)
        self.rows = {}

    def window(self, store, t, lookback, horizon):
        if t >= len(store.dates):
            raise IndexError("特异收益标签超过可见日期")
        need = lookback + horizon + ENTRY_LAG
        start = t + 1 - need
        last = t - horizon - ENTRY_LAG
        out = np.full((need, len(store.symbols)), np.nan)
        if last < 0:
            return out
        if self.industry is not None:
            lo = len(self.industry.days)
            if lo <= last:
                self.industry.append(store.dates[lo:last+1], store.mask[lo:last+1])
        self.rows = {i: row for i, row in self.rows.items() if i >= start}
        wanted = range(last, max(start, 0) - 1, -_day_stride(horizon))
        missing = [i for i in wanted if i not in self.rows]
        with threadpool_limits(limits=1, user_api="blas"):
            for offset in range(0, len(missing), 32):
                idx = np.asarray(missing[offset:offset + 32])
                raw = {key: store.panel_for(key)[idx] for key in RAW_STYLE_NAMES if key in store.factors}
                if SIZE_NAME not in raw:
                    raise ValueError("lgbm_barra 缺少 style_size")
                style, weights = _style_rows(raw, store.mask[idx])
                entry = idx + ENTRY_LAG
                returns = price_return(_adjusted_prices(store, "open", entry),
                                       _adjusted_prices(store, "open", entry + horizon))
                for j, i in enumerate(idx):
                    day = self.industry.days[i] if self.industry is not None else None
                    self.rows[i], _ = _fit_cross_section(returns[j], style[j], weights[j], day)
        for i in wanted:
            out[i - start] = self.rows[i]
        return out


def specific_window(owner, ctx, need):
    if need == 1:
        return np.full((1, len(ctx.symbols)), np.nan)
    cache = getattr(owner, "_specific_labels", None)
    if cache is None:
        cache = owner._specific_labels = SpecificLabels(ctx._store)
    return cache.window(ctx._store, ctx._t, owner.lookback, owner.horizon)


class _BarraCursor:
    """账面放在策略实例上，只补信号日已经能算的行。"""

    def __init__(self, key, horizon: int, vol_window: int, label: str, barra_lambda: float):
        self.key = key
        self.horizon = max(1, int(horizon))
        self.vol_window = max(20, int(vol_window))
        self.label_name = str(label)
        self.barra_lambda = float(barra_lambda)
        self.n = 0
        self.cap = 0
        self.style_k = 0
        self.need_harvest = True
        self.xt: Optional[np.ndarray] = None
        self.weights: Optional[np.ndarray] = None
        self.daily: Optional[np.ndarray] = None
        self.fwd: Optional[np.ndarray] = None
        self.resid_1d: Optional[np.ndarray] = None
        self.factor_ret: Optional[np.ndarray] = None
        self.harvest: Optional[np.ndarray] = None
        self.label_arr: Optional[np.ndarray] = None
        self._daily_done = 0
        self._fwd_done = 0
        self._new_daily = (0, 0)
        self._new_fwd = (0, 0)
        self._industry = None
        self._announced = False

    def advance(self, store, through: int) -> _BarraBook:
        end = int(through) + 1
        n_visible = len(store.dates)
        if end < 1 or end > n_visible:
            raise IndexError(f"账面只能写到可见长度 {n_visible}，收到 {end}")
        if end > self.n:
            with threadpool_limits(limits=1, user_api="blas"):
                self._extend(store, end)
        return self._view(end)

    def _view(self, n: int) -> _BarraBook:
        if self.xt is None or self.style_k <= 0:
            raise ValueError("lgbm_barra 账面还没有风格暴露")
        harvest = self.harvest[:n] if self.need_harvest else np.broadcast_to(np.nan, self.weights[:n].shape)
        return _BarraBook(
            label=self.label_arr[:n],
            harvest=harvest,
            expo=self.xt[:n, :, : self.style_k],
            xt=ExposureRows(self.xt[:n], self._industry),
            weights=self.weights[:n],
            style_k=self.style_k,
        )

    def _extend(self, store, end: int) -> None:
        n_stocks = len(store.symbols)
        lo = self.n
        style, weights = self._style_chunk(store, lo, end)
        if self.style_k and int(style.shape[2]) != self.style_k:
            raise ValueError("风格列数在追加过程中变了")
        if not lo:
            self._industry = _industry_history(store.symbols)
        if self._industry is not None:
            self._industry.append(store.dates[lo:end], store.mask[lo:end])
        self._ensure(end, n_stocks, int(style.shape[2]))
        self.xt[lo:end] = style
        self.weights[lo:end] = weights
        self._fill_returns(store, end)
        if self.daily is not None:
            self._fit_daily()
        self._fit_labels()
        if self.need_harvest:
            self._fill_harvest(lo, end)
        self.n = end
        if not self._announced:
            self._announce()
            self._announced = True

    def _announce(self) -> None:
        h = self.horizon
        win = self.vol_window
        if self.label_name == "style":
            logger.info("lgbm_barra 标签=风格收割 x'f̂·H window=%s", win)
        elif self.label_name == "resid":
            logger.info("lgbm_barra 标签=持有期特异收益 residual(r, X_T) H=%s", h)
        elif self.label_name == "raw":
            logger.info("lgbm_barra 标签=持有期收益 window=%s", win)
        elif self.label_name == "sharpe":
            logger.info("lgbm_barra 标签=持有期收益/Barra总风险 window=%s", win)
        else:
            logger.info(
                "lgbm_barra 标签=效用 r-λσ² Barra λ=%s window=%s",
                self.barra_lambda,
                win,
            )

    def _style_chunk(self, store, lo: int, hi: int):
        raw: Dict[str, np.ndarray] = {}
        for name in RAW_STYLE_NAMES:
            try:
                arr = store.panel_for(name)[:hi]
            except KeyError:
                continue
            if arr.shape[0] < hi or arr.shape[1] != len(store.symbols):
                continue
            raw[name] = arr[lo:hi]
        if SIZE_NAME not in raw:
            raise ValueError("lgbm_barra 缺少 style_size，无法组 Barra 暴露（需已入库 CNE5 风格因子）")
        mask = np.asarray(store.mask, dtype=bool)[:hi][lo:hi]
        if lo == 0:
            logger.info("lgbm_barra 组装 Barra 暴露 %s 日 × %s 只", hi, len(store.symbols))
        return _style_rows(raw, mask)

    def _ensure(self, rows: int, n_stocks: int, style_k: int) -> None:
        if self.xt is None:
            self.style_k = style_k
            self._allocate(max(rows, 32), n_stocks, style_k)
        elif rows > self.cap:
            self._grow(max(rows, self.cap + max(128, self.cap // 3)))

    def _allocate(self, cap: int, n_stocks: int, width: int) -> None:
        self.cap = int(cap)
        self.xt = np.full((self.cap, n_stocks, width), np.nan, dtype=np.float64)
        self.weights = np.full((self.cap, n_stocks), np.nan, dtype=np.float64)
        if self.need_harvest or self.label_name in ("sharpe", "util"):
            self.daily = np.full_like(self.weights, np.nan)
            self.resid_1d = np.full_like(self.weights, np.nan)
            self.factor_ret = np.full((self.cap, self.style_k), np.nan)
        if self.label_name != "style":
            self.fwd = np.full_like(self.weights, np.nan)
        if self.need_harvest:
            self.harvest = np.full_like(self.weights, np.nan)
        self.label_arr = np.full((self.cap, n_stocks), np.nan, dtype=np.float64)

    def _grow(self, cap: int) -> None:
        old = self.cap

        def _longer(arr):
            if arr is None:
                return None
            shape = (cap,) + arr.shape[1:]
            out = np.full(shape, np.nan, dtype=np.float64)
            out[:old] = arr[:old]
            return out

        self.xt = _longer(self.xt)
        self.weights = _longer(self.weights)
        self.daily = _longer(self.daily)
        self.fwd = _longer(self.fwd)
        self.resid_1d = _longer(self.resid_1d)
        self.factor_ret = _longer(self.factor_ret)
        self.harvest = _longer(self.harvest)
        self.label_arr = _longer(self.label_arr)
        self.cap = int(cap)

    def _fit(self, t, returns):
        day = self._industry.days[t] if self._industry is not None else None
        return _fit_cross_section(returns, self.xt[t], self.weights[t], day)

    def _fill_returns(self, store, end: int) -> None:
        h = self.horizon
        if self.daily is not None:
            daily_lo = self._daily_done
            daily_hi = end - 1
            _write_return(self.daily, store, "close", daily_lo, daily_hi, 1)
            self._daily_done = daily_hi
            self._new_daily = (daily_lo, daily_hi)
        if self.fwd is None:
            return
        fwd_lo = self._fwd_done
        fwd_hi = end - h - ENTRY_LAG
        if fwd_hi > fwd_lo:
            _write_return(self.fwd, store, "open", fwd_lo, fwd_hi, h, ENTRY_LAG)
            self._fwd_done = fwd_hi
        self._new_fwd = (fwd_lo, self._fwd_done)

    def _fit_daily(self) -> None:
        lo, hi = self._new_daily
        for t in range(lo, hi):
            if not np.isfinite(self.daily[t]).any():
                continue
            resid, beta = self._fit(t, self.daily[t])
            self.resid_1d[t] = resid
            if beta.size > 1:
                take = min(self.style_k, int(beta.size) - 1)
                self.factor_ret[t, :take] = beta[1 : 1 + take]

    def _fit_labels(self) -> None:
        lo, hi = self._new_fwd
        name = self.label_name
        if name == "style" or hi <= lo:
            return
        if name == "raw":
            self.label_arr[lo:hi] = self.fwd[lo:hi]
            return
        if name == "resid":
            for t in range(lo, hi):
                if not np.isfinite(self.fwd[t]).any():
                    continue
                resid, _beta = self._fit(t, self.fwd[t])
                self.label_arr[t] = resid
            return
        self._fill_risk_labels(lo, hi)

    def _fill_risk_labels(self, lo: int, hi: int) -> None:
        if hi <= lo:
            return
        win = self.vol_window
        base_day = max(0, lo - win)
        spec = _rolling_nanstd(self.resid_1d[base_day:hi], win, min_obs=20)
        spec = np.where(np.isfinite(spec) & (spec >= VOL_FLOOR), spec, VOL_FLOOR)
        h = float(self.horizon)
        for t in range(lo, hi):
            if not np.isfinite(self.fwd[t]).any():
                continue
            a = max(0, t - win)
            block = self.factor_ret[a:t, : self.style_k]
            okf = np.isfinite(block).all(axis=1)
            row = self.fwd[t].copy()
            if int(okf.sum()) >= 20:
                sample = np.cov(block[okf], rowvar=False)
                if np.ndim(sample) == 0:
                    sample = np.array([[float(sample)]], dtype=np.float64)
                cov = _shrink_cov(sample, int(okf.sum()))
                x = self.xt[t, :, : self.style_k]
                finite = np.all(np.isfinite(x), axis=1)
                if finite.any():
                    xt = x[finite]
                    sys = np.einsum("nk,kl,nl->n", xt, cov, xt)
                    var = np.maximum(sys, 0.0) + np.square(spec[t - base_day, finite])
                    h_var = var * h
                    base = self.fwd[t, finite]
                    if self.label_name == "sharpe":
                        with np.errstate(invalid="ignore", divide="ignore"):
                            got = base / np.sqrt(np.maximum(h_var, VOL_FLOOR**2))
                        row[finite] = np.where(np.isfinite(got), got, base)
                    else:
                        got = base - self.barra_lambda * h_var
                        row[finite] = np.where(np.isfinite(h_var), got, base)
            self.label_arr[t] = row

    def _fill_harvest(self, lo: int, end: int) -> None:
        win = self.vol_window
        h = self.horizon
        for t in range(lo, end):
            self.harvest[t] = _harvest_row(
                self.xt[t, :, : self.style_k], self.factor_ret, t, win, h
            )
            if self.label_name == "style":
                self.label_arr[t] = self.harvest[t]


def barra_book(
    store,
    horizon: int,
    vol_window: int,
    label: str,
    barra_lambda: float,
    *,
    through: Optional[int] = None,
    owner=None,
) -> _BarraBook:
    """账面挂在 ``owner``（策略实例）上，追加到信号日 ``through``。"""
    key = (int(horizon), int(vol_window), str(label), round(float(barra_lambda), 6))
    holder = store if owner is None else owner
    cur = getattr(holder, "_barra_cursor", None)
    if cur is None or getattr(cur, "key", None) != key:
        cur = _BarraCursor(
            key, int(horizon), int(vol_window), str(label), float(barra_lambda)
        )
        cur.need_harvest = bool(label == "style" or getattr(owner, "harvest", True)
                                or getattr(owner, "pos_style", False))
        setattr(holder, "_barra_cursor", cur)
    end = len(store.dates) - 1 if through is None else int(through)
    return cur.advance(store, end)


def _feature_z(
    factor_hist: Sequence[np.ndarray],
    signs: Sequence[float],
    uni: np.ndarray,
    i: int,
    extra: Optional[np.ndarray] = None,
) -> np.ndarray:
    z_cols = []
    for panel, sign in zip(factor_hist, signs):
        raw = np.asarray(panel[i], dtype=np.float64) * float(sign)
        z_cols.append(_cs_winsor_z(raw, uni))
    if extra is not None:
        extra_arr = np.asarray(extra, dtype=np.float64)
        if extra_arr.ndim == 1:
            extra_arr = extra_arr[:, None]
        for j in range(int(extra_arr.shape[1])):
            z_cols.append(_cs_winsor_z(extra_arr[:, j], uni))
    if not z_cols:
        return np.empty((int(uni.shape[0]), 0), dtype=np.float64)
    return np.column_stack(z_cols)


def stack_barra_xy(
    factor_hist: Sequence[np.ndarray],
    signs: Sequence[float],
    label_hist: np.ndarray,
    mask_hist: np.ndarray,
    *,
    lookback: int,
    horizon: int,
    seed: int = 42,
    group_cap: int = MAX_GROUP,
    sampling: str = "tails",
    label: str = "uniform",
    expo_hist: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = _day_stride(horizon)
    rng = np.random.default_rng(int(seed) % (2**31))
    mask = np.asarray(mask_hist, dtype=bool)
    lab = np.asarray(label_hist, dtype=np.float64)
    expo = None if expo_hist is None else np.asarray(expo_hist, dtype=np.float64)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[int] = []
    last = int(lookback) - 1
    i = last
    extra_k = 0 if expo is None or expo.ndim < 3 else int(expo.shape[2])
    n_f = len(factor_hist) + extra_k
    while i >= 0 and len(xs) < MAX_GROUPS:
        uni = mask[i]
        y = _cs_winsor_z(lab[i], uni)
        extra = None if expo is None else expo[i]
        z = _feature_z(factor_hist, signs, uni, i, extra)
        row_ok = uni & np.isfinite(y) & np.all(np.isfinite(z), axis=1)
        if int(row_ok.sum()) < 8:
            i -= step
            continue
        xx, yy = _cap_group(z[row_ok], y[row_ok], group_cap, rng, mode=sampling, label=label)
        xs.append(xx)
        ys.append(yy)
        groups.append(int(yy.shape[0]))
        i -= step
    if not xs:
        return (
            np.empty((0, n_f), dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    return np.vstack(xs), np.concatenate(ys), np.asarray(groups, dtype=np.int32)


def combine_scores_lgbm_barra(
    factor_hist: Sequence[np.ndarray],
    signs: Sequence[float],
    label_hist: np.ndarray,
    mask_hist: np.ndarray,
    *,
    lookback: int,
    horizon: int,
    min_rows: int = DEFAULT_MIN_ROWS,
    blend: float = DEFAULT_BLEND,
    expo_hist: Optional[np.ndarray] = None,
    rank_options: RankOptions = RankOptions(),
    model: Optional[object] = None,
) -> Tuple[np.ndarray, Optional[object]]:
    today_uni = np.asarray(mask_hist[-1], dtype=bool)
    today_panels = [np.asarray(p)[-1] for p in factor_hist]
    eq = _equal_winsor_z(today_panels, signs, today_uni)
    empty = np.full(today_uni.shape, np.nan, dtype=np.float64)
    if not factor_hist:
        return empty, None
    fitted = model
    if fitted is None:
        need = int(lookback) + int(horizon)
        if any(np.asarray(p).shape[0] < need for p in factor_hist):
            return eq, None
        lgb = _try_lightgbm()
        if lgb is None:
            logger.warning("未安装 lightgbm，lgbm_barra 回退等权 z-score")
            return eq, None
        x, y, groups = stack_barra_xy(
            factor_hist,
            signs,
            label_hist,
            mask_hist,
            lookback=lookback,
            horizon=horizon,
            seed=42 + int(lookback) + int(horizon),
            group_cap=rank_options.limit,
            sampling=rank_options.sampling,
            label=rank_options.label,
            expo_hist=expo_hist,
        )
        need_rows = max(int(min_rows), 80 * len(factor_hist))
        if groups.size < MIN_GROUPS or x.shape[0] < need_rows:
            return eq, None
        try:
            fitted = _fit_ranker(
                lgb, x, y, groups, n_jobs=rank_options.jobs, label_scheme=rank_options.label,
            )
        except Exception:
            logger.exception("lgbm_barra 排序拟合失败，回退等权")
            return eq, None

    today_x = None if expo_hist is None else np.asarray(expo_hist, dtype=np.float64)[-1]
    z = _feature_z(factor_hist, signs, today_uni, -1, today_x)
    tree = np.full(today_uni.shape, np.nan, dtype=np.float64)
    ok = today_uni & np.all(np.isfinite(z), axis=1)
    if int(ok.sum()) == 0:
        return eq, fitted
    tree[ok] = _score_model(fitted, z[ok])
    tz = cross_section_z(tree, ok)
    b = float(np.clip(blend, 0.0, 1.0))
    both = np.isfinite(tz) & np.isfinite(eq)
    out = eq.copy()
    out[both] = (1.0 - b) * eq[both] + b * tz[both]
    only_tree = np.isfinite(tz) & ~np.isfinite(eq)
    out[only_tree] = tz[only_tree]
    return out, fitted


class LgbmBarraTopK(Strategy):
    name = "lgbm_barra"

    @classmethod
    def from_cli(cls, args, allocator):
        if not args.factor:
            raise SystemExit("lgbm_barra 需要 --factor，逗号分隔，如 a,b,c")
        try:
            legs = parse_factor_list(args.factor)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        n = args.n if args.n is not None else DEFAULT_N
        spec = spec_from_cli(getattr(args, "rebalance", None) or "20")
        lookback = int(getattr(args, "lookback", None) or DEFAULT_LOOKBACK)
        horizon = int(getattr(args, "horizon", None) or DEFAULT_HORIZON)
        refit = int(
            getattr(args, "refit", None)
            if getattr(args, "refit", None) is not None
            else DEFAULT_REFIT
        )
        blend = float(
            getattr(args, "blend", None) if getattr(args, "blend", None) is not None else DEFAULT_BLEND
        )
        smooth = float(
            getattr(args, "smooth", None) if getattr(args, "smooth", None) is not None else DEFAULT_SMOOTH
        )
        label = str(getattr(args, "label", None) or DEFAULT_LABEL).strip().lower()
        vol_window = int(getattr(args, "vol_window", None) or DEFAULT_VOL_WINDOW)
        barra_lambda = float(
            getattr(args, "barra_lambda", None)
            if getattr(args, "barra_lambda", None) is not None
            else DEFAULT_BARRA_LAMBDA
        )
        if lookback < 60:
            raise SystemExit("lgbm_barra --lookback 至少为 60（默认 252）")
        if horizon < 1:
            raise SystemExit("lgbm_barra --horizon 至少为 1（默认 20）")
        if refit < 1:
            raise SystemExit("lgbm_barra --refit 至少为 1（默认 20，同一模型沿用天数）")
        if not 0.0 <= blend <= 1.0:
            raise SystemExit("lgbm_barra --blend 须在 0 与 1 之间（树分权重）")
        if not 0.0 <= smooth < 1.0:
            raise SystemExit("lgbm_barra --smooth 须在 [0, 1)")
        harvest = float(
            getattr(args, "harvest", None)
            if getattr(args, "harvest", None) is not None
            else DEFAULT_HARVEST
        )
        if label not in LABELS:
            raise SystemExit("lgbm_barra --label 须是 resid、raw、util、sharpe 或 style")
        if vol_window < 20:
            raise SystemExit("lgbm_barra --vol-window 至少为 20")
        if barra_lambda < 0:
            raise SystemExit("lgbm_barra --barra-lambda 须 >= 0")
        if not 0.0 <= harvest <= 1.0:
            raise SystemExit("lgbm_barra --harvest 须在 0 与 1 之间（树外再叠收割的权重）")
        pos_style = bool(getattr(args, "pos_style", False))
        neutral = bool(getattr(args, "neutral", False))
        resid_x = bool(getattr(args, "resid_x", False))
        retain = int(getattr(args, "retain_rank", None) or 0)
        hurdle = float(getattr(args, "specific_hurdle", None) or 0)
        if retain < 0 or not np.isfinite(hurdle) or hurdle < 0:
            raise ValueError("retain_rank 和 specific_hurdle 须非负")
        if hurdle:
            args.specific_report = True
        rates = {key: getattr(args, key, value) for key, value in trading_costs.default_costs().items()}
        return cls(
            legs,
            n=n,
            allocator=allocator,
            rebalance=spec,
            lookback=lookback,
            horizon=horizon,
            refit=refit,
            blend=blend,
            smooth=smooth,
            rank_options=RankOptions.from_args(args),
            label=label,
            vol_window=vol_window,
            barra_lambda=barra_lambda,
            harvest=harvest,
            pos_style=pos_style,
            neutral=neutral,
            resid_x=resid_x, retain_rank=retain,
            economic_gate=EconomicGate(horizon, rates, hurdle) if hurdle else None,
        )

    @classmethod
    def cli_fields(cls):
        return [
            cli_field("factor", "因子列表", "str", required=True, placeholder="a,b,-c"),
            n_field(DEFAULT_N),
            rebalance_field("20", placeholder="daily / weekly / 20"),
            cli_field("lookback", "LGBM回看天数", "int", default=DEFAULT_LOOKBACK),
            cli_field("horizon", "LGBM持有期", "int", default=DEFAULT_HORIZON),
            cli_field("refit", "同一模型沿用交易日数", "int", default=DEFAULT_REFIT),
            cli_field("blend", "树分权重", "float", default=DEFAULT_BLEND),
            *RankOptions.fields(),
            cli_field("smooth", "上期分数平滑", "float", default=DEFAULT_SMOOTH),
            cli_field("label", "Barra标签 resid/raw/util/sharpe/style", "str", default=DEFAULT_LABEL),
            cli_field("vol_window", "风险估计窗口", "int", default=DEFAULT_VOL_WINDOW),
            cli_field("barra_lambda", "效用风险厌恶", "float", default=DEFAULT_BARRA_LAMBDA),
            cli_field("harvest", "树外再叠收割的权重，默认0", "float", default=DEFAULT_HARVEST),
            cli_field("pos_style", "只在正风格（x'f̂>0）里按树选", "bool", default=False),
            cli_field("neutral", "树分对X_T回归取残差再排序", "bool", default=False),
            cli_field("retain_rank", "已有持仓保留至该名次，0 关闭", "int", default=0),
            cli_field("specific_hurdle", "历史特异预测增益 / 成本门槛，0 关闭", "float", default=0.),
            cli_field("resid_x", "resid时把因子也对X_T残差化", "bool", default=False),
        ]

    @classmethod
    def panel_kwargs(cls, args) -> dict:
        legs = parse_factor_list(args.factor)
        names = [name for name, _sign in legs]
        extra = [name for name in RAW_STYLE_NAMES if name not in names]
        return {"compact": True, "factors": names + extra}

    @classmethod
    def warmup(cls, args) -> int:
        lookback = int(getattr(args, "lookback", None) or DEFAULT_LOOKBACK)
        horizon = int(getattr(args, "horizon", None) or DEFAULT_HORIZON)
        vol_window = int(getattr(args, "vol_window", None) or DEFAULT_VOL_WINDOW)
        return lookback + horizon + max(vol_window, 60) + 5

    @classmethod
    def run_tag(cls, args) -> str:
        legs = parse_factor_list(args.factor)
        parts = [("m" if s < 0 else "") + n for n, s in legs]
        tag = "lgbmbarra_" + "_".join(parts)
        spec = parse_rebalance(getattr(args, "rebalance", None) or "20")
        tag += spec.tag_suffix()
        lookback = int(getattr(args, "lookback", None) or DEFAULT_LOOKBACK)
        horizon = int(getattr(args, "horizon", None) or DEFAULT_HORIZON)
        refit = DEFAULT_REFIT if getattr(args, "refit", None) is None else int(args.refit)
        blend = getattr(args, "blend", None)
        b = DEFAULT_BLEND if blend is None else float(blend)
        label = str(getattr(args, "label", None) or DEFAULT_LABEL).strip().lower()
        lam = getattr(args, "barra_lambda", None)
        lam_v = DEFAULT_BARRA_LAMBDA if lam is None else float(lam)
        hv = getattr(args, "harvest", None)
        hv_v = DEFAULT_HARVEST if hv is None else float(hv)
        pos = bool(getattr(args, "pos_style", False))
        neu = bool(getattr(args, "neutral", False))
        rx = bool(getattr(args, "resid_x", False))
        tag += (
            f"_lgb{lookback}h{horizon}rf{refit}rk{int(round(b * 100))}{label}"
            f"l{int(round(lam_v * 10))}xt1hv{int(round(hv_v * 100))}"
            f"{'xr' if rx else ''}"
            f"{'ps' if pos else ''}{'nt' if neu else ''}"
        )
        return tag

    def __init__(
        self,
        factors: Sequence[FactorLeg] | Sequence[str],
        n: int = DEFAULT_N,
        allocator: Allocator | None = None,
        rebalance: str | RebalanceSpec = "20",
        lookback: int = DEFAULT_LOOKBACK,
        horizon: int = DEFAULT_HORIZON,
        refit: int = DEFAULT_REFIT,
        min_rows: int = DEFAULT_MIN_ROWS,
        blend: float = DEFAULT_BLEND,
        smooth: float = DEFAULT_SMOOTH,
        label: str = DEFAULT_LABEL,
        vol_window: int = DEFAULT_VOL_WINDOW,
        barra_lambda: float = DEFAULT_BARRA_LAMBDA,
        harvest: float = DEFAULT_HARVEST,
        pos_style: bool = False,
        neutral: bool = False,
        resid_x: bool = False,
        retain_rank=0, economic_gate=None,
        rank_options: RankOptions = RankOptions(),
    ):
        legs: List[FactorLeg] = []
        for item in factors:
            if isinstance(item, str):
                legs.extend(parse_factor_list(item))
            else:
                name, sign = item
                legs.append((str(name), float(sign)))
        if not legs:
            raise ValueError("lgbm_barra 至少需要一个因子")
        self.legs = legs
        self.rank_options = rank_options
        self.n = max(1, int(n))
        self.allocator = allocator or EqualWeight()
        self.rebalance = (
            parse_rebalance(rebalance) if not isinstance(rebalance, RebalanceSpec) else rebalance
        )
        self.lookback = max(60, int(lookback))
        self.horizon = max(1, int(horizon))
        self.refit = max(1, int(refit))
        self.min_rows = max(80, int(min_rows))
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.smooth = float(np.clip(smooth, 0.0, 0.95))
        self.label = str(label or DEFAULT_LABEL).strip().lower()
        self.vol_window = max(20, int(vol_window))
        self.barra_lambda = max(0.0, float(barra_lambda))
        self.harvest = float(np.clip(harvest, 0.0, 1.0))
        self.pos_style = bool(pos_style)
        self.neutral = bool(neutral)
        self.resid_x = bool(resid_x)
        self.retain_rank = retain_rank
        self.economic_gate = economic_gate
        self._gate = RebalanceGate(self.rebalance)
        self.last_model: Optional[object] = None
        self._fitted_t: Optional[int] = None
        self._prev_score: Optional[np.ndarray] = None
        self._last_harvest: Optional[np.ndarray] = None

    @property
    def factor_names(self) -> List[str]:
        return [name for name, _ in self.legs]

    def _need_refit(self, t: int) -> bool:
        if self.last_model is None or self._fitted_t is None:
            return True
        return int(t) - int(self._fitted_t) >= int(self.refit)

    def _lgbm_score(self, ctx: DayContext) -> np.ndarray:
        need = self.lookback + self.horizon + ENTRY_LAG if self._need_refit(ctx._t) else 1
        t = int(ctx._t)
        mask = ctx.mask_history(need)
        labels_only = (self.label == "resid" and not self.resid_x and not self.neutral
                       and not self.pos_style and self.harvest == 0)
        if labels_only:
            book = None
            label_hist = specific_window(self, ctx, need)
        else:
            book = barra_book(ctx._store, self.horizon, self.vol_window, self.label,
                              self.barra_lambda, through=t, owner=self)
            label_hist = _window2(book.label, t, need)
        signs = [sign for _, sign in self.legs]
        if self.label == "resid" and self.resid_x:
            factor_hist = [
                _window2(residual_factor_panel(ctx._store, book, name), t, need)
                for name, _ in self.legs
            ]
        else:
            factor_hist = [ctx.history(name, need) for name, _ in self.legs]
        use_xt = self.label != "resid"
        if self.label == "resid" and (self.neutral or self.harvest > 0 or self.pos_style or self.resid_x):
            logger.warning(
                "lgbm_barra resid 是纯残差标签，--neutral/--harvest/--pos-style 会把风格加回组合"
            )
        expo_hist = _window2(book.expo, t, need) if use_xt else None
        reuse = None if self._need_refit(t) else self.last_model
        score, fitted = combine_scores_lgbm_barra(
            factor_hist,
            signs,
            label_hist,
            mask,
            lookback=self.lookback,
            horizon=self.horizon,
            min_rows=self.min_rows,
            blend=self.blend,
            expo_hist=expo_hist,
            rank_options=self.rank_options,
            model=reuse,
        )
        if self._need_refit(t):
            if fitted is None:
                ctx.model_fallback = "reuse_previous_model" if self.last_model is not None else "fit_unavailable"
            if fitted is not None:
                self.last_model = fitted
                self._fitted_t = t
            elif self.last_model is not None:
                score, _ = combine_scores_lgbm_barra(
                    factor_hist,
                    signs,
                    label_hist,
                    mask,
                    lookback=self.lookback,
                    horizon=self.horizon,
                    min_rows=self.min_rows,
                    blend=self.blend,
                    expo_hist=expo_hist,
                    rank_options=self.rank_options,
                    model=self.last_model,
                )
        else:
            self.last_model = fitted if fitted is not None else self.last_model
        today = np.asarray(mask[-1], dtype=bool)
        if book is not None and (self.harvest > 0 or self.pos_style):
            self._last_harvest = np.asarray(book.harvest[t], dtype=np.float64)
            score = _mix_harvest(score, self._last_harvest, today, self.harvest)
        if self._prev_score is not None and self._prev_score.shape == score.shape and self.smooth > 0:
            both = np.isfinite(score) & np.isfinite(self._prev_score)
            mixed = score.copy()
            mixed[both] = (1.0 - self.smooth) * score[both] + self.smooth * self._prev_score[both]
            score = mixed
        if self.neutral:
            xt_today = _active_design(np.asarray(book.xt[t], dtype=np.float64), book.style_k)
            score = _residualize_score(score, xt_today, today)
        self._prev_score = np.asarray(score, dtype=np.float64)
        return score

    def score(self, ctx: DayContext) -> TargetHoldings:
        held = self._gate.skip(ctx)
        if held is not None:
            return held

        values = self._lgbm_score(ctx)
        if not (ctx.universe() & np.isfinite(values)).any():
            return self._gate.missing(ctx)
        if self.pos_style and self._last_harvest is not None:
            hv = np.asarray(self._last_harvest, dtype=np.float64)
            if hv.shape == values.shape:
                values = np.where(np.isfinite(hv) & (hv > 0), values, np.nan)
        tradable = ctx.universe() & np.isfinite(values)
        pick = (buffered_picks(values, tradable, ctx.position, self.n, self.retain_rank)
                if self.retain_rank > self.n else top_indices(values, tradable, self.n))
        if not pick.size:
            weights = np.zeros(len(ctx.symbols))
            return self._gate.remember(
                TargetHoldings.from_array(ctx.asof, ctx.execute_on, ctx.symbols, weights)
            )
        weights = self.allocator.size(ctx, pick)
        if self.economic_gate and not self.economic_gate.accept(ctx, values, weights):
            return TargetHoldings.hold(ctx, "gain_below_cost")
        return self._gate.remember(
            TargetHoldings.from_array(ctx.asof, ctx.execute_on, ctx.symbols, weights)
        )
