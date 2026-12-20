#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把因子宽表、远期收益和股票池对齐成筛选用的数组。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from DataStore.returns import ENTRY_LAG


def match_factor_name(name: str, token: str) -> bool:
    text = str(token).strip()
    if not text:
        return False
    if text.endswith("*"):
        return str(name).startswith(text[:-1])
    return str(name) == text


def filter_names(
    names: Sequence[str],
    only: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
) -> list:
    """``only`` / ``exclude`` 支持精确名和 ``prefix*``。"""
    chosen = []
    allow = [str(token).strip() for token in (only or ()) if str(token).strip()]
    deny = [str(token).strip() for token in (exclude or ()) if str(token).strip()]
    for name in names:
        if allow and not any(match_factor_name(name, token) for token in allow):
            continue
        if deny and any(match_factor_name(name, token) for token in deny):
            continue
        chosen.append(str(name))
    return chosen


def label_window(
    dates: Sequence[str],
    end: Optional[str],
    horizon: int,
) -> Tuple[str, str]:
    """返回信号终点和行情加载终点。

    信号日 T 的标签是 open[T+1+horizon] / open[T+1] - 1，所以加载终点比信号
    终点多 horizon+1 个交易日。日历不够长时停在最后一天。
    """
    if int(horizon) < 1:
        raise ValueError("horizon 必须为正整数")
    days = _norm_dates(dates)
    if not days:
        raise ValueError("交易日为空")
    if end is None or str(end).strip() == "":
        signal_end = days[-1]
    else:
        end_s = pd.Timestamp(end).strftime("%Y-%m-%d")
        prior = [day for day in days if day <= end_s]
        if not prior:
            raise ValueError(f"交易日历里没有不晚于 {end_s} 的日期")
        signal_end = prior[-1]
    idx = days.index(signal_end)
    load_end = days[min(idx + int(horizon) + ENTRY_LAG, len(days) - 1)]
    return signal_end, load_end


def align_panels(
    factors: Mapping[str, pd.DataFrame],
    forward: pd.DataFrame,
    mask: Optional[pd.DataFrame] = None,
) -> Tuple[pd.Index, pd.Index, Dict[str, np.ndarray], np.ndarray]:
    """对齐到远期收益的日期和股票。掩码为假的位置改成缺失。"""
    if forward is None or forward.empty:
        raise ValueError("远期收益为空")
    fwd_frame = _norm_frame(forward)
    dates = fwd_frame.index
    symbols = fwd_frame.columns
    fwd = fwd_frame.to_numpy(dtype=np.float64, copy=True)
    blocked = None
    if mask is not None:
        blocked = ~_norm_frame(mask).reindex(index=dates, columns=symbols, fill_value=False)
        blocked = blocked.to_numpy(dtype=bool, copy=False)
        fwd = np.where(blocked, np.nan, fwd)
    panels: Dict[str, np.ndarray] = {}
    for name, frame in factors.items():
        aligned = _norm_frame(frame).reindex(index=dates, columns=symbols)
        values = aligned.to_numpy(dtype=np.float64, copy=True)
        if blocked is not None:
            values = np.where(blocked, np.nan, values)
        panels[str(name)] = values
    return dates, symbols, panels, fwd


def drop_empty(panels: Mapping[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], list]:
    kept: Dict[str, np.ndarray] = {}
    dropped = []
    for name, values in panels.items():
        if np.isfinite(np.asarray(values)).any():
            kept[str(name)] = np.asarray(values, dtype=np.float64)
        else:
            dropped.append(str(name))
    return kept, dropped


@dataclass
class LoadedScreen:
    dates: pd.Index
    symbols: pd.Index
    panels: Dict[str, np.ndarray]
    forward: np.ndarray
    dropped: list
    signal_end: str
    load_end: str


@dataclass
class PreparedScreen:
    """行情和股票池已对齐。因子通过 ``read`` 逐个展开。"""

    dates: pd.Index
    symbols: pd.Index
    forward: np.ndarray
    names: list
    read: object
    signal_end: str
    load_end: str


def load_screen(
    *,
    start: str,
    end: Optional[str],
    horizon: int,
    universe: str,
    only: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    adjust: Optional[str] = None,
    as_of: Optional[str] = None,
) -> LoadedScreen:
    """把匹配到的因子一次装进内存。标签在完整开盘价上计算后再切到信号区间。"""
    from DataStore.factor_panel_loader import FactorPanelLoader

    forward, mask, signal_end, load_end = _market_window(
        start=start,
        end=end,
        horizon=horizon,
        universe=universe,
        adjust=adjust,
        as_of=as_of,
    )
    loader = FactorPanelLoader()
    names = filter_names(loader.list_factors(), only, exclude)
    if not names:
        raise ValueError("没有匹配到因子")
    loaded = loader.load_many(
        names,
        start_date=str(forward.index[0]),
        end_date=str(forward.index[-1]),
        symbols=list(forward.columns),
    )
    frames = {}
    for name in names:
        frame = loaded.get(name)
        if frame is None or frame.empty:
            frames[name] = pd.DataFrame(index=forward.index, columns=forward.columns)
        else:
            frames[name] = frame
    _dates, _symbols, panels, fwd = align_panels(frames, forward, mask)
    kept, dropped = drop_empty(panels)
    if not kept:
        raise ValueError("匹配到的因子在信号区间内全是缺失")
    return LoadedScreen(
        dates=forward.index,
        symbols=forward.columns,
        panels=kept,
        forward=fwd,
        dropped=dropped,
        signal_end=signal_end,
        load_end=load_end,
    )


def prepare_screen(
    *,
    start: str,
    end: Optional[str],
    horizon: int,
    universe: str,
    only: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    adjust: Optional[str] = None,
    as_of: Optional[str] = None,
) -> PreparedScreen:
    """对齐行情，并打开逐个读取的因子库。不把全库面板留在内存里。"""
    from DataStore.factor_scatter import FactorStore

    forward, mask, signal_end, load_end = _market_window(
        start=start,
        end=end,
        horizon=horizon,
        universe=universe,
        adjust=adjust,
        as_of=as_of,
    )
    store = FactorStore()
    names = filter_names(store.list_names(), only, exclude)
    if not names:
        raise ValueError("没有匹配到因子")
    blocked = None
    if mask is not None:
        blocked = ~_norm_frame(mask).reindex(index=forward.index, columns=forward.columns, fill_value=False)
        blocked = blocked.to_numpy(dtype=bool, copy=False)
    fwd = forward.to_numpy(dtype=np.float64, copy=True)
    if blocked is not None:
        fwd = np.where(blocked, np.nan, fwd)
    store.open([str(day) for day in forward.index], [str(symbol) for symbol in forward.columns], blocked)
    return PreparedScreen(
        dates=forward.index,
        symbols=forward.columns,
        forward=fwd,
        names=names,
        read=store.read,
        signal_end=signal_end,
        load_end=load_end,
    )


def _market_window(
    *,
    start: str,
    end: Optional[str],
    horizon: int,
    universe: str,
    adjust: Optional[str],
    as_of: Optional[str] = None,
):
    """信号区间上的远期收益和股票池掩码。标签在完整开盘价上计算后再切片。"""
    from DataStore import MarketPanelLoader, default_adjust
    from FactorEvaluates.return_calculator import ReturnCalculator
    from Universes.catalog import build_mask

    market = MarketPanelLoader()
    calendar = market.storage.list_trade_dates(start_date=start)
    if as_of:
        cutoff = pd.Timestamp(as_of).strftime("%Y-%m-%d")
        calendar = [day for day in _norm_dates(calendar) if day <= cutoff]
    signal_end, load_end = label_window(calendar, end, horizon)
    mode = default_adjust() if adjust is None else str(adjust)
    open_panel = market.load_field(
        "open",
        start_date=start,
        end_date=load_end,
        adjust=mode,
    )
    open_panel = _norm_frame(open_panel).loc[:load_end]
    if open_panel.empty:
        raise ValueError("开盘价面板为空")
    lag = int(horizon) + ENTRY_LAG
    if len(open_panel) <= lag:
        raise ValueError("行情不足以构造一条已实现的远期收益")
    load_end = str(open_panel.index[-1])
    signal_end = min(signal_end, str(open_panel.index[-lag - 1]))
    forward = ReturnCalculator(open_panel).get(int(horizon))
    signal_dates = [
        day
        for day in forward.index
        if day >= pd.Timestamp(start).strftime("%Y-%m-%d") and day <= signal_end
    ]
    if not signal_dates:
        raise ValueError("信号区间内没有交易日")
    forward = forward.loc[signal_dates]
    open_signal = open_panel.reindex(index=forward.index, columns=forward.columns)
    mask = build_mask(
        universe,
        open_signal.index,
        open_signal.columns,
        open_signal,
        market.storage,
    )
    return forward, mask, signal_end, load_end


def _norm_dates(dates: Sequence[str]) -> list:
    days = []
    seen = set()
    for raw in dates:
        if raw is None or str(raw).strip() == "":
            continue
        day = pd.Timestamp(raw).strftime("%Y-%m-%d")
        if day in seen:
            continue
        seen.add(day)
        days.append(day)
    days.sort()
    return days


def _norm_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out = out[~pd.Index(out.index).duplicated(keep="last")]
    return out.sort_index()
