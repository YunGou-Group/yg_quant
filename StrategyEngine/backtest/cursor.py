#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""回测可见视图：同一块缓冲逐日写入，策略读不到游标之后的行情。"""

from __future__ import annotations

from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..context import DayContext
from .panel import PanelStore

_IndexKey = Union[int, np.integer, slice, tuple]


def _time_stop(key: _IndexKey, n: int) -> None:
    """下标或切片右端超过可见长度就报错。右端等于可见长度是合法的开区间。"""
    if isinstance(key, tuple):
        if key:
            _time_stop(key[0], n)
        return
    if isinstance(key, slice):
        stop = key.stop
        if stop is None:
            return
        if isinstance(stop, (int, np.integer)):
            end = int(stop)
            if end < 0:
                end += n
            if end > n:
                raise IndexError(f"切片右端 {stop} 超过可见长度 {n}")
            return
        raise IndexError(f"不支持的切片右端 {stop!r}")
    if isinstance(key, (int, np.integer)):
        i = int(key)
        if i < 0:
            i += n
        if i < 0 or i >= n:
            raise IndexError(f"下标 {key} 超过可见长度 {n}")
        return
    if isinstance(key, np.ndarray) and np.issubdtype(key.dtype, np.integer):
        if key.size:
            if int(key.max()) >= n or int(key.min()) < -n:
                raise IndexError(f"下标超过可见长度 {n}")
        return


class GrowingArray:
    """公开形状等于当前可见长度。缓冲后部保持空值，绕过形状也读不到未来收盘。"""

    def __init__(self, buf: np.ndarray, visible_of):
        self._buf = buf
        self._visible_of = visible_of

    def _n(self) -> int:
        return int(self._visible_of())

    def __array__(self, dtype=None, copy=None):
        arr = self._buf[: self._n()]
        if copy:
            return np.array(arr, dtype=dtype, copy=True)
        if dtype is not None and arr.dtype != np.dtype(dtype):
            return arr.astype(dtype, copy=False)
        return arr

    def __getitem__(self, key):
        n = self._n()
        _time_stop(key, n)
        return self._buf[:n][key]

    def __len__(self) -> int:
        return self._n()

    @property
    def shape(self):
        n = self._n()
        return (n,) + self._buf.shape[1:]

    @property
    def ndim(self) -> int:
        return int(self._buf.ndim)

    @property
    def dtype(self):
        return self._buf.dtype

    def copy(self) -> np.ndarray:
        return np.array(self._buf[: self._n()], copy=True)


class _FieldMap:
    """Allocate sealed buffers only for fields actually read by the strategy."""

    def __init__(self, source, buffers, visible_of):
        self._source = source
        self._buffers = buffers
        self._views = {}
        self._visible = visible_of

    def __getitem__(self, key: str) -> GrowingArray:
        if key not in self._views:
            src = self._source[key]
            buf = np.full(src.shape, np.nan, dtype=src.dtype)
            n = self._visible()
            buf[:n] = src[:n]
            self._buffers[key] = buf
            self._views[key] = GrowingArray(buf, self._visible)
        return self._views[key]

    def get(self, key: str, default=None):
        return self[key] if key in self else default

    def __contains__(self, key: object) -> bool:
        return key in self._source

    def keys(self):
        return self._source.keys()

    def items(self):
        return ((key, self[key]) for key in self)

    def __iter__(self):
        return iter(self._source)


class SealedDates:
    """只暴露已经写入的交易日。``[-1]`` 是信号日。"""

    def __init__(self, dates: Sequence[str], visible_of):
        self._dates = [str(d) for d in dates]
        self._visible_of = visible_of

    def _n(self) -> int:
        return int(self._visible_of())

    def __len__(self) -> int:
        return self._n()

    def __iter__(self) -> Iterator[str]:
        return iter(self._dates[: self._n()])

    def __getitem__(self, key):
        n = self._n()
        _time_stop(key, n)
        return self._dates[:n][key]

    def __contains__(self, item: object) -> bool:
        return str(item) in self._dates[: self._n()]


class VisiblePanel:
    """策略看到的面板。成交、涨跌停、分红、退市继续读原始 ``PanelStore``。"""

    def __init__(self, source: PanelStore):
        self._src = source
        n_dates = len(source.dates)
        self._visible = 0
        self.symbols = list(source.symbols)
        self.active_index = int(source.active_index)
        self.active_start = source.active_start
        self._market_buf: Dict[str, np.ndarray] = {}
        self._factor_buf: Dict[str, np.ndarray] = {}
        self._mask_buf = np.zeros((n_dates, len(self.symbols)), dtype=bool)
        self.dates = SealedDates(source.dates, self.visible_count)
        self.market = _FieldMap(source.market, self._market_buf, self.visible_count)
        self.factors = _FieldMap(source.factors, self._factor_buf, self.visible_count)
        self.mask = GrowingArray(self._mask_buf, self.visible_count)
        del n_dates

    def visible_count(self) -> int:
        return int(self._visible)

    @property
    def run_dates(self) -> List[str]:
        return list(self.dates[self.active_index :])

    def reveal(self, visible: int) -> None:
        """把可见长度推进到 ``visible``，只拷贝新的几行。"""
        visible = int(visible)
        n_dates = len(self._src.dates)
        if visible < self._visible or visible > n_dates:
            raise IndexError(f"可见长度 {visible} 不在 [{self._visible}, {n_dates}]")
        if visible == self._visible:
            return
        lo = self._visible
        for name, buf in self._market_buf.items():
            buf[lo:visible] = self._src.market[name][lo:visible]
        for name, buf in self._factor_buf.items():
            buf[lo:visible] = self._src.factors[name][lo:visible]
        self._mask_buf[lo:visible] = self._src.mask[lo:visible]
        self._visible = visible

    def panel_for(self, field: str) -> GrowingArray:
        key = str(field)
        if key in self.market:
            return self.market[key]
        if key in self.factors:
            return self.factors[key]
        raise KeyError(self._src._missing_message(key))

    def market_row(self, field: str, t: int) -> np.ndarray:
        key = str(field)
        panel = self.market.get(key)
        if panel is None:
            raise KeyError(self._src._missing_message(key, kind="行情"))
        return np.array(panel[t], copy=True)

    def factor_row(self, name: str, t: int) -> np.ndarray:
        key = str(name)
        panel = self.factors.get(key)
        if panel is None:
            raise KeyError(self._src._missing_message(key, kind="因子"))
        return np.array(panel[t], dtype=np.float64, copy=True)

    def day_context(
        self,
        t: int,
        *,
        position: np.ndarray,
        cash: float,
        value: float,
        execute_on: Optional[str],
    ) -> DayContext:
        return DayContext(
            store=self,
            t=t,
            asof=self.dates[t],
            execute_on=execute_on,
            position=position,
            cash=cash,
            value=value,
        )
