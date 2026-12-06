#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""因子数值运行时。

行情视图的右端是当天。自己的 signal 在计算第 t 天时只能读到昨天及更早。
宽表上的滚动均值、求和、标准差、极值、相关，以及已接入的公式，都由一次前向扫描写完。
FactorUpdater 对每个因子仍只调用一次 calculate，不按日重算整段前缀。
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional, Union

import numpy as np
import pandas as pd
from numba import njit, prange
from pandas._libs.window.aggregations import (
    roll_max as _c_max,
    roll_mean as _c_mean,
    roll_min as _c_min,
    roll_sum as _c_sum,
    roll_var as _c_var,
)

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
        if key.size and (int(key.max()) >= n or int(key.min()) < -n):
            raise IndexError(f"下标超过可见长度 {n}")
        return
    raise IndexError(f"不支持的下标 {key!r}")


class VisibleFrame:
    """二维面板。公开行数等于当前可见长度，历史行是原缓冲上的视图。"""

    def __init__(self, buf: np.ndarray, visible_of: Callable[[], int]):
        self._buf = np.asarray(buf)
        self._visible_of = visible_of

    def _n(self) -> int:
        return int(self._visible_of())

    def __len__(self) -> int:
        return self._n()

    @property
    def shape(self):
        n = self._n()
        return (n,) + self._buf.shape[1:]

    def __getitem__(self, key):
        n = self._n()
        _time_stop(key, n)
        return self._buf[:n][key]

    def history(self, window: int) -> np.ndarray:
        """右端是当天的视图，不复制。不足 window 时返回已有的前缀。"""
        n = self._n()
        width = int(window)
        if width < 1:
            raise ValueError("window 必须为正整数")
        start = max(0, n - width)
        return self._buf[start:n]


class SignalFrame:
    """第 t 天只能读 [0, t)，只能写第 t 行，且只能写一次。"""

    def __init__(self, buf: np.ndarray, t: int):
        self._buf = buf
        self._t = int(t)
        self._written = False

    def __len__(self) -> int:
        return self._t

    @property
    def shape(self):
        return (self._t,) + self._buf.shape[1:]

    def __getitem__(self, key):
        _time_stop(key, self._t)
        return self._buf[: self._t][key]

    def write(self, row: np.ndarray) -> None:
        if self._written:
            raise RuntimeError("当天信号只能写一次")
        values = np.asarray(row, dtype=np.float64)
        if values.shape != (self._buf.shape[1],):
            raise ValueError(f"信号行长度应为 {self._buf.shape[1]}，收到 {values.shape}")
        self._buf[self._t] = values
        self._written = True


class DayContext:
    """某一天的可见输入。t 从 0 起，行情长度是 t+1。"""

    def __init__(self, fields: Mapping[str, VisibleFrame], signal: SignalFrame, t: int):
        self._fields = fields
        self.signal = signal
        self.t = int(t)

    def history(self, field: str, window: int) -> np.ndarray:
        try:
            frame = self._fields[field]
        except KeyError as exc:
            raise KeyError(f"没有行情字段 {field}") from exc
        return frame.history(window)


class PythonDayFactor:
    def on_day(self, ctx: DayContext) -> None:
        raise NotImplementedError


def run_python(factor: PythonDayFactor, fields: Mapping[str, np.ndarray]) -> np.ndarray:
    """按天调用 on_day。用于越界测试和量出 Python 回调开销。"""
    names = list(fields)
    if not names:
        raise ValueError("至少需要一个行情字段")
    sample = np.asarray(fields[names[0]])
    if sample.ndim != 2:
        raise ValueError("行情字段须为 (日, 股)")
    n_dates, n_stocks = sample.shape
    arrays = {name: np.asarray(values) for name, values in fields.items()}
    for name, values in arrays.items():
        if values.shape != sample.shape:
            raise ValueError(f"{name} 形状 {values.shape} 与 {sample.shape} 不一致")
    out = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    state = {"n": 0}
    views = {name: VisibleFrame(values, lambda: state["n"]) for name, values in arrays.items()}
    for t in range(n_dates):
        state["n"] = t + 1
        factor.on_day(DayContext(views, SignalFrame(out, t), t))
    return out


class Alpha101Day(PythonDayFactor):
    """(close - open) / ((high - low) + 0.001)，只使用当天。"""

    def on_day(self, ctx: DayContext) -> None:
        opened = ctx.history("open", 1)[-1]
        high = ctx.history("high", 1)[-1]
        low = ctx.history("low", 1)[-1]
        close = ctx.history("close", 1)[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (close - opened) / ((high - low) + 0.001)
        value = np.where(np.isfinite(close), value, np.nan)
        ctx.signal.write(value)


def _as_f64(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


@njit(cache=True, parallel=True)
def _scan_vol_rel_ma5(vol: np.ndarray, close: np.ndarray, out: np.ndarray) -> None:
    """近 3 日均量 / 此前 20 日均量 * (-sinh(1.5*u))，u 为近 100 日高低位。"""
    t_count, n_count = vol.shape
    for j in prange(n_count):
        for i in range(t_count):
            out[i, j] = np.nan
            if i < 99:
                continue
            lo = close[i, j]
            hi = lo
            bad = not np.isfinite(lo)
            if not bad:
                for k in range(i - 99, i):
                    v = close[k, j]
                    if not np.isfinite(v):
                        bad = True
                        break
                    if v < lo:
                        lo = v
                    elif v > hi:
                        hi = v
            if bad:
                continue
            span = hi - lo
            if not (span > 0.0):
                continue
            a = vol[i, j]
            b = vol[i - 1, j]
            c = vol[i - 2, j]
            if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
                continue
            acc = 0.0
            bad_vol = False
            for k in range(i - 22, i - 2):
                v = vol[k, j]
                if not np.isfinite(v):
                    bad_vol = True
                    break
                acc += v
            if bad_vol:
                continue
            u = 2.0 * (close[i, j] - lo) / span - 1.0
            out[i, j] = ((a + b + c) / 3.0) / (acc / 20.0) * (-np.sinh(1.5 * u))


@njit(cache=True, parallel=True)
def _scan_bias5(close: np.ndarray, out: np.ndarray) -> None:
    """100 * (close - MA5) / MA5。窗口内任一缺失则为缺失。"""
    t_count, n_count = close.shape
    for j in prange(n_count):
        for i in range(t_count):
            out[i, j] = np.nan
            if i < 4:
                continue
            acc = 0.0
            bad = False
            for k in range(i - 4, i + 1):
                v = close[k, j]
                if not np.isfinite(v):
                    bad = True
                    break
                acc += v
            if bad:
                continue
            ma = acc / 5.0
            if ma == 0.0:
                out[i, j] = np.nan
                continue
            out[i, j] = 100.0 * (close[i, j] - ma) / ma


@njit(cache=True, parallel=True)
def _scan_alpha006(opened: np.ndarray, volume: np.ndarray, close: np.ndarray, out: np.ndarray) -> None:
    """-corr(open, volume, 10)。无收盘价的格子保持缺失，与 Alpha 落表一致。"""
    t_count, n_count = opened.shape
    for j in prange(n_count):
        for i in range(t_count):
            out[i, j] = np.nan
            if i < 9 or not np.isfinite(close[i, j]):
                continue
            n_obs = 10
            sum_x = 0.0
            sum_y = 0.0
            bad = False
            for k in range(i - 9, i + 1):
                x = opened[k, j]
                y = volume[k, j]
                if not (np.isfinite(x) and np.isfinite(y)):
                    bad = True
                    break
                sum_x += x
                sum_y += y
            if bad:
                continue
            mean_x = sum_x / n_obs
            mean_y = sum_y / n_obs
            ss_x = 0.0
            ss_y = 0.0
            ss_xy = 0.0
            for k in range(i - 9, i + 1):
                dx = opened[k, j] - mean_x
                dy = volume[k, j] - mean_y
                ss_x += dx * dx
                ss_y += dy * dy
                ss_xy += dx * dy
            if ss_x <= 0.0 or ss_y <= 0.0:
                continue
            out[i, j] = -(ss_xy / np.sqrt(ss_x * ss_y))


@njit(cache=True, parallel=True)
def _scan_alpha101(opened: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, out: np.ndarray) -> None:
    t_count, n_count = close.shape
    for j in prange(n_count):
        for i in range(t_count):
            c = close[i, j]
            if not np.isfinite(c):
                out[i, j] = np.nan
                continue
            out[i, j] = (c - opened[i, j]) / ((high[i, j] - low[i, j]) + 0.001)


def scan_vol_rel_ma5(vol: np.ndarray, close: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    left = _as_f64(vol)
    right = _as_f64(close)
    dest = out if out is not None else np.empty(left.shape, dtype=np.float64)
    _scan_vol_rel_ma5(left, right, dest)
    return dest


def scan_bias5(close: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    values = _as_f64(close)
    dest = out if out is not None else np.empty(values.shape, dtype=np.float64)
    _scan_bias5(values, dest)
    return dest


def scan_alpha006(
    opened: np.ndarray,
    volume: np.ndarray,
    close: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    left = _as_f64(opened)
    mid = _as_f64(volume)
    right = _as_f64(close)
    dest = out if out is not None else np.empty(left.shape, dtype=np.float64)
    _scan_alpha006(left, mid, right, dest)
    return dest


def scan_alpha101(
    opened: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    o = _as_f64(opened)
    h = _as_f64(high)
    l = _as_f64(low)
    c = _as_f64(close)
    dest = out if out is not None else np.empty(c.shape, dtype=np.float64)
    _scan_alpha101(o, h, l, c, dest)
    return dest


def _check_window(window: int, min_periods: int) -> None:
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if min_periods > window:
        raise ValueError(f"min_periods {min_periods} must be <= window {window}")


def _window_bounds(n: int, window: int):
    start = np.arange(n, dtype=np.int64) - (window - 1)
    if n:
        start[start < 0] = 0
    end = np.arange(1, n + 1, dtype=np.int64)
    return start, end


def _as_columns(data: np.ndarray) -> np.ndarray:
    """转成每只股票一行的 float64，并把 inf 当成缺失。这和 pandas rolling 进 C 内核之前的处理一样。"""
    values = np.array(data, dtype=np.float64, copy=True)
    if values.size:
        np.copyto(values, np.nan, where=np.isinf(values))
    return np.ascontiguousarray(values.T)


def _map_columns(data: np.ndarray, window: int, fn) -> np.ndarray:
    cols = _as_columns(data)
    n_sym, t_count = cols.shape
    if t_count == 0 or n_sym == 0:
        return np.empty((t_count, n_sym), dtype=np.float64)
    start, end = _window_bounds(t_count, window)
    out = np.empty((n_sym, t_count), dtype=np.float64)
    for j in range(n_sym):
        out[j] = fn(cols[j], start, end)
    return out.T


def _std_from_var(var: np.ndarray) -> np.ndarray:
    with np.errstate(all='ignore'):
        std = np.sqrt(var)
    std[var < 0] = 0
    return std


def _reduce(data: np.ndarray, window: int, min_periods: int, kind: str, ddof: int = 1) -> np.ndarray:
    _check_window(window, min_periods)
    if kind == 'mean':
        return _map_columns(data, window, lambda col, s, e: _c_mean(col, s, e, min_periods))
    if kind == 'sum':
        return _map_columns(data, window, lambda col, s, e: _c_sum(col, s, e, min_periods))
    if kind == 'min':
        return _map_columns(data, window, lambda col, s, e: _c_min(col, s, e, min_periods))
    if kind == 'max':
        return _map_columns(data, window, lambda col, s, e: _c_max(col, s, e, min_periods))
    if kind == 'var':
        return _map_columns(data, window, lambda col, s, e: _c_var(col, s, e, min_periods, ddof))
    if kind == 'std':
        return _map_columns(
            data, window, lambda col, s, e: _std_from_var(_c_var(col, s, e, min_periods, ddof))
        )
    raise ValueError(f'未知滚动归约: {kind}')


def _pair_corr(
    left: np.ndarray, right: np.ndarray, window: int, min_periods: int, as_cov: bool
) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError(f'相关的两侧形状不一致: {left.shape} vs {right.shape}')
    _check_window(window, min_periods)
    a_cols = _as_columns(left)
    b_cols = _as_columns(right)
    n_sym, t_count = a_cols.shape
    if t_count == 0 or n_sym == 0:
        return np.empty((t_count, n_sym), dtype=np.float64)
    start, end = _window_bounds(t_count, window)
    out = np.empty((n_sym, t_count), dtype=np.float64)
    with np.errstate(all="ignore"):
        for j in range(n_sym):
            # pandas prep_binary：任一侧缺失，两侧同时记缺失。
            a = a_cols[j] + 0.0 * b_cols[j]
            b = b_cols[j] + 0.0 * a_cols[j]
            mean_xy = _c_mean(a * b, start, end, min_periods)
            mean_x = _c_mean(a, start, end, min_periods)
            mean_y = _c_mean(b, start, end, min_periods)
            count = _c_sum((~np.isnan(a + b)).astype(np.float64), start, end, 0)
            cov = (mean_xy - mean_x * mean_y) * (count / (count - 1.0))
            if as_cov:
                out[j] = cov
            else:
                x_var = _c_var(a, start, end, min_periods, 1)
                y_var = _c_var(b, start, end, min_periods, 1)
                out[j] = cov / np.sqrt(x_var * y_var)
    return out.T


class _NumRoll:
    """与 pandas rolling 同一套规则：inf 先视为缺失，只跳过 NaN，有效个数不够则为缺失。"""

    def __init__(self, frame: Union[pd.DataFrame, pd.Series], window: int, min_periods: int):
        self.frame = frame
        self.window = int(window)
        self.min_periods = int(min_periods)

    def _matrix(self):
        obj = self.frame
        if isinstance(obj, pd.Series):
            raw = np.ascontiguousarray(obj.to_numpy(dtype=np.float64, copy=False)).reshape(-1, 1)
            return raw, True
        raw = obj.to_numpy(dtype=np.float64, copy=False)
        if raw.ndim != 2:
            raw = np.asarray(raw, dtype=np.float64).reshape(len(obj), -1)
        return np.ascontiguousarray(raw), False

    def _wrap(self, values: np.ndarray, single: bool):
        if single:
            return FastSeries(values[:, 0], index=self.frame.index, name=getattr(self.frame, "name", None))
        return FastFrame(values, index=self.frame.index, columns=self.frame.columns)

    def _other(self, other, single: bool) -> np.ndarray:
        if single:
            if isinstance(other, pd.Series):
                aligned = other.reindex(self.frame.index)
                raw = aligned.to_numpy(dtype=np.float64, copy=False)
            else:
                raw = np.asarray(other, dtype=np.float64)
            return np.ascontiguousarray(raw).reshape(-1, 1)
        if not isinstance(other, pd.DataFrame):
            raise TypeError("宽表相关的另一侧需要 DataFrame")
        same = other.index.equals(self.frame.index) and other.columns.equals(self.frame.columns)
        if same:
            raw = other.to_numpy(dtype=np.float64, copy=False)
        else:
            raw = other.reindex(index=self.frame.index, columns=self.frame.columns).to_numpy(dtype=np.float64)
        return np.ascontiguousarray(raw)

    def _pandas(self):
        obj = self.frame
        if isinstance(obj, pd.Series):
            base = pd.Series(obj.to_numpy(), index=obj.index, name=obj.name)
            return base.rolling(self.window, min_periods=self.min_periods)
        base = pd.DataFrame(obj.to_numpy(), index=obj.index, columns=obj.columns)
        return base.rolling(self.window, min_periods=self.min_periods)

    def mean(self):
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "mean"), single)

    def sum(self):
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "sum"), single)

    def min(self, *args, **kwargs):
        if args or kwargs:
            return self._pandas().min(*args, **kwargs)
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "min"), single)

    def max(self, *args, **kwargs):
        if args or kwargs:
            return self._pandas().max(*args, **kwargs)
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "max"), single)

    def std(self, ddof: int = 1, *args, **kwargs):
        if args or kwargs:
            return self._pandas().std(ddof=ddof, *args, **kwargs)
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "std", int(ddof)), single)

    def var(self, ddof: int = 1, *args, **kwargs):
        if args or kwargs:
            return self._pandas().var(ddof=ddof, *args, **kwargs)
        values, single = self._matrix()
        return self._wrap(_reduce(values, self.window, self.min_periods, "var", int(ddof)), single)

    def corr(self, other):
        values, single = self._matrix()
        right = self._other(other, single)
        return self._wrap(_pair_corr(values, right, self.window, self.min_periods, False), single)

    def cov(self, other):
        values, single = self._matrix()
        right = self._other(other, single)
        return self._wrap(_pair_corr(values, right, self.window, self.min_periods, True), single)

    def rank(self, *args, **kwargs):
        return self._pandas().rank(*args, **kwargs)

    def skew(self, **kwargs):
        return self._pandas().skew(**kwargs)

    def kurt(self, **kwargs):
        return self._pandas().kurt(**kwargs)

    def apply(self, *args, **kwargs):
        return self._pandas().apply(*args, **kwargs)


def roll(frame: Union[pd.DataFrame, pd.Series], window: int, min_periods: Optional[int] = None) -> _NumRoll:
    """宽表或序列的滚动对象。min_periods 缺省等于窗口，和 pandas 一致。"""
    w = int(window)
    mp = w if min_periods is None else int(min_periods)
    _check_window(w, mp)
    return _NumRoll(frame, w, mp)


class FastSeries(pd.Series):
    @property
    def _constructor(self):
        return FastSeries

    @property
    def _constructor_expanddim(self):
        return FastFrame

    def rolling(self, window, min_periods=None, *args, **kwargs):
        if args or kwargs or not isinstance(window, (int, np.integer)):
            return pd.Series.rolling(self, window, min_periods=min_periods, *args, **kwargs)
        return roll(self, int(window), min_periods)


class FastFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return FastFrame

    @property
    def _constructor_sliced(self):
        return FastSeries

    def rolling(self, window, min_periods=None, *args, **kwargs):
        if args or kwargs or not isinstance(window, (int, np.integer)):
            return pd.DataFrame.rolling(self, window, min_periods=min_periods, *args, **kwargs)
        return roll(self, int(window), min_periods)


def as_fast_frame(frame: pd.DataFrame) -> FastFrame:
    """价格引擎的宽表。已经是 FastFrame 时不复制。"""
    if isinstance(frame, FastFrame):
        return frame
    return FastFrame(frame.to_numpy(copy=False), index=frame.index, columns=frame.columns)


def pack_symbol_rows(
    codes: np.ndarray, columns: Mapping[str, np.ndarray]
) -> tuple:
    """按已排好的股票行打包。不补交易日空档，所以窗口和 groupby 一样落在相邻观测上。"""
    n = len(codes)
    names = list(columns)
    if n == 0:
        empty = {name: np.empty((0, 0), dtype=np.float64) for name in names}
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), empty
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.empty(change.size + 1, dtype=np.int64)
    ends = np.empty(change.size + 1, dtype=np.int64)
    starts[0] = 0
    if change.size:
        starts[1:] = change
        ends[:-1] = change
    ends[-1] = n
    lengths = ends - starts
    max_len = int(lengths.max())
    n_sym = int(len(starts))
    packed = {}
    for name in names:
        arr = np.full((max_len, n_sym), np.nan, dtype=np.float64)
        raw = np.asarray(columns[name], dtype=np.float64)
        for j in range(n_sym):
            a = int(starts[j])
            b = int(ends[j])
            arr[: b - a, j] = raw[a:b]
        packed[name] = arr
    return starts, ends, packed


def unpack_symbol_rows(packed: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    if len(ends) == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(int(ends[-1]), dtype=np.float64)
    for j in range(len(starts)):
        a = int(starts[j])
        b = int(ends[j])
        out[a:b] = packed[: b - a, j]
    return out
