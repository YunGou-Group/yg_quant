#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""风格收益：同一张 X_T 上对契约 B 远期收益做截面 WLS。

r = a + X f + e。f 是风格当天的因子收益，不是因子值。
不做 open shift；收益只来自传入的远期收益面板。
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .exposure import ExposureMatrix, _align
from .regression import Design
from .attribution import signal_weights


class StyleReturnEngine:
    def __init__(self, min_obs=20, weighting="market_cap"):
        if weighting not in ("equal", "market_cap"):
            raise ValueError(f"未知风格收益权重 {weighting}")
        self.weighting = weighting
        self.min_obs = int(min_obs)

    def fit_day(self, design, returns, weights=None, min_obs=None):
        valid = design.valid_rows() & np.isfinite(returns)
        if self.weighting == "equal":
            weights = None
        if weights is not None:
            valid &= np.isfinite(weights) & (weights > 0)
            weights = weights[valid]
        return design.take(valid).solve(
            returns[valid], self.min_obs if min_obs is None else min_obs, weights
        )

    def estimate_day(self, x, returns, min_obs=None, weights=None):
        design = x if isinstance(x, Design) else Design(np.asarray(x, dtype=np.float64))
        return self.fit_day(design, np.asarray(returns).reshape(-1), weights, min_obs).coefficients

    def estimate(
        self,
        returns: pd.DataFrame,
        exposures: ExposureMatrix,
        mask: Optional[pd.DataFrame] = None,
        min_obs: Optional[int] = None,
    ) -> pd.DataFrame:
        """逐日 WLS：r = a + Xf + e。返回 date × (intercept + 风格) 的 f_t。"""
        ret_n = returns.copy()
        ret_n.index = pd.to_datetime(ret_n.index).strftime("%Y-%m-%d")
        ret_n.columns = [str(c) for c in ret_n.columns]
        dates = ret_n.index
        symbols = ret_n.columns
        aligned = exposures.align(dates, symbols)
        y = ret_n.to_numpy(dtype=np.float64)
        if mask is None:
            m = np.isfinite(y)
        else:
            m = _align(mask.astype(float), dates, symbols).fillna(0).to_numpy() > 0
            m = m & np.isfinite(y)
        weight = aligned.weights.to_numpy() if aligned.weights is not None else None
        out = np.full((len(dates), len(aligned.names) + 1), np.nan)
        if aligned.names:
            for t, design in enumerate(aligned.designs()):
                out[t] = self.estimate_day(design, np.where(m[t], y[t], np.nan),
                                           min_obs, None if weight is None else weight[t])
        return pd.DataFrame(out, index=dates, columns=["intercept", *aligned.names])

    def factor_return(
        self,
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        mask: Optional[pd.DataFrame] = None,
        min_obs: Optional[int] = None,
    ) -> pd.Series:
        """因子组合日收益 λ_t：当日样本上 r = a + λ z(F) + e 的斜率。"""
        factor_n = factor.copy()
        factor_n.index = pd.to_datetime(factor_n.index).strftime("%Y-%m-%d")
        factor_n.columns = [str(c) for c in factor_n.columns]
        ret_n = _align(returns, factor_n.index, factor_n.columns)
        y = factor_n.to_numpy(dtype=np.float64)
        r = ret_n.to_numpy(dtype=np.float64)
        if mask is None:
            m = np.isfinite(y) & np.isfinite(r)
        else:
            m = _align(mask.astype(float), factor_n.index, factor_n.columns).fillna(0).to_numpy() > 0
            m = m & np.isfinite(y) & np.isfinite(r)
        lam = [self.factor_return_day(y[t, :, None], np.where(m[t], r[t], np.nan), min_obs)[0]
               for t in range(len(y))]
        return pd.Series(lam, index=factor_n.index, name="factor_return")

    def factor_return_day(self, factors, returns, min_obs=None):
        r = np.asarray(returns, dtype=np.float64).reshape(-1)
        signals = np.asarray(factors, dtype=np.float64).reshape(len(r), -1)
        ok = np.isfinite(r)
        w, _ = signal_weights(signals, ok, self.min_obs if min_obs is None else min_obs)
        return w.T @ np.where(ok, r, 0.)


def estimate_style_returns(
    returns: pd.DataFrame,
    exposures: ExposureMatrix,
    mask: Optional[pd.DataFrame] = None,
    min_obs: int = 20,
) -> pd.DataFrame:
    return StyleReturnEngine(min_obs=min_obs).estimate(
        returns, exposures, mask=mask, min_obs=min_obs
    )
