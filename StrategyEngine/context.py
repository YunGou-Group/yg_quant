#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交易日快照：策略当天唯一输入。回测与以后的 QMT 共用。"""

from __future__ import annotations

from typing import List, Optional, Protocol, runtime_checkable

import numpy as np

from DailyUpdates.storage.price_adjust import ADJUSTABLE_FIELDS, ADJ_VOLUME_FIELDS


@runtime_checkable
class PanelView(Protocol):
    """截面数据源。回测是 PanelStore，实盘可以换成 QMT 快照。"""

    symbols: List[str]
    mask: np.ndarray
    dates: List[str]

    def market_row(self, field: str, t: int) -> np.ndarray: ...

    def factor_row(self, name: str, t: int) -> np.ndarray: ...

    def panel_for(self, field: str) -> np.ndarray: ...


class DayContext:
    def __init__(
        self,
        *,
        store: PanelView,
        t: int,
        asof: str,
        execute_on: Optional[str],
        position: np.ndarray,
        cash: float,
        value: float,
    ):
        self._store = store
        self._t = int(t)
        self.asof = str(asof)
        self.execute_on = execute_on
        self.symbols: List[str] = store.symbols
        self.position = np.asarray(position, dtype=np.float64)
        self.cash = float(cash)
        self.value = float(value)
        self.model_fallback = ""

    def universe(self) -> np.ndarray:
        return self._store.mask[self._t].copy()

    def market(self, field: str) -> np.ndarray:
        return self._store.market_row(field, self._t)

    def factor(self, name: str) -> np.ndarray:
        return self._store.factor_row(name, self._t)

    @property
    def dates(self):
        """可见交易日，右端是信号日。"""
        return self._store.dates

    def window_bounds(self, lookback: int) -> tuple:
        """历史窗口在面板上的 [t0, t1)。t1 是信号日的下一行，不含未来。"""
        n = int(lookback)
        if n < 1:
            raise ValueError("lookback 必须为正整数")
        t1 = self._t + 1
        return max(0, t1 - n), t1

    def history(self, field: str, lookback: int, *, columns=None, adjust="hfq") -> np.ndarray:
        """截至信号日。股票价格默认后复权，可用 adjust="none" 查看原价。

        先切窗口和标的，再做复权。没有复权因子的自定义数组或 ETF 沿用输入口径。
        """
        if adjust not in ("hfq", "none"):
            raise ValueError("adjust 必须为 hfq 或 none")
        n = int(lookback)
        t0, t1 = self.window_bounds(n)
        cols = slice(None) if columns is None else np.atleast_1d(columns)
        data = self._store.panel_for(field)[t0:t1, cols]
        out = np.empty((n, data.shape[1]), dtype=np.float64)
        pad = n - len(data)
        out[:pad] = np.nan
        if (adjust == "hfq" and field in ADJUSTABLE_FIELDS
                and "adj_factor" in getattr(self._store, "market", {})):
            adj = self._store.panel_for("adj_factor")[t0:t1, cols]
            op = np.divide if field in ADJ_VOLUME_FIELDS else np.multiply
            with np.errstate(invalid="ignore", divide="ignore"):
                op(data, adj, out=out[pad:])
            out[pad:][~np.isfinite(adj) | (adj <= 0)] = np.nan
        else:
            out[pad:] = data
        return out

    def mask_history(self, lookback: int) -> np.ndarray:
        """股票池窗口，右端为 asof。长度不足时前部补 False。"""
        n = int(lookback)
        if n < 1:
            raise ValueError("lookback 必须为正整数")
        t0, t1 = self.window_bounds(n)
        sl = np.asarray(self._store.mask[t0:t1], dtype=bool)
        if sl.shape[0] == n:
            return sl.copy()
        pad = np.zeros((n - sl.shape[0], sl.shape[1]), dtype=bool)
        return np.vstack([pad, sl])
