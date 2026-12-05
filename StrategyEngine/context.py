#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交易日快照：策略当天唯一输入。回测与以后的 QMT 共用。"""

from __future__ import annotations

from typing import List, Optional, Protocol, runtime_checkable

import numpy as np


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

    def history(self, field: str, lookback: int) -> np.ndarray:
        """窗口右端为 asof（含当天），不会读到未来。"""
        n = int(lookback)
        if n < 1:
            raise ValueError("lookback 必须为正整数")
        t0, t1 = self.window_bounds(n)
        sl = self._store.panel_for(field)[t0:t1]
        if sl.shape[0] == n:
            return sl.copy()
        pad = np.full((n - sl.shape[0], sl.shape[1]), np.nan, dtype=np.float64)
        return np.vstack([pad, sl])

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
