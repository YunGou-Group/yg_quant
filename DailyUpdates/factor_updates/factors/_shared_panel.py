#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""引擎共用的长宽表工具。

只缓存「同一份行情 DataFrame」上的规范化长表和字段宽表。
用弱引用核对对象身份，避免 ``id()`` 回收复用把旧宽表发给新行情。
不改变 BaseFactor 契约：自定义因子仍接收原始 data，可不走这里。
"""

from __future__ import annotations

import threading
import weakref
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_LOCK = threading.RLock()
_FRAME_CACHE: Dict[int, Tuple[weakref.ReferenceType, pd.DataFrame]] = {}
_WIDE_CACHE: Dict[int, Tuple[weakref.ReferenceType, Dict[str, pd.DataFrame]]] = {}


def _alive(cache: dict, obj: pd.DataFrame):
    entry = cache.get(id(obj))
    if entry is None:
        return None
    ref, payload = entry
    if ref() is obj:
        return payload
    cache.pop(id(obj), None)
    return None


def stock_frame(data: pd.DataFrame) -> pd.DataFrame:
    """规范化长表。同一行情对象复用，供价量 / 财务 / 风格引擎共享。"""
    with _LOCK:
        hit = _alive(_FRAME_CACHE, data)
        if hit is not None:
            return hit

    frame = data
    if "ts_code" not in frame.columns and "symbol" in frame.columns:
        frame = frame.rename(columns={"symbol": "ts_code"})
    if "trade_date" not in frame.columns and "date" in frame.columns:
        frame = frame.rename(columns={"date": "trade_date"})
    frame = frame.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.strftime("%Y-%m-%d")
    frame["ts_code"] = frame["ts_code"].astype(str)
    frame = frame.loc[~frame["ts_code"].str.startswith("index_")]
    frame = frame.sort_values(["ts_code", "trade_date"])

    with _LOCK:
        hit = _alive(_FRAME_CACHE, data)
        if hit is not None:
            return hit
        _FRAME_CACHE.clear()
        _WIDE_CACHE.clear()
        _FRAME_CACHE[id(data)] = (weakref.ref(data), frame)
        return frame


def to_wide(frame: pd.DataFrame, field: str) -> pd.DataFrame:
    if field not in frame.columns:
        raise ValueError(f"缺少行情字段: {field}")
    with _LOCK:
        bucket = _alive(_WIDE_CACHE, frame)
        if bucket is not None and field in bucket:
            return bucket[field]

    wide = frame.pivot(index="trade_date", columns="ts_code", values=field)
    wide = wide.apply(pd.to_numeric, errors="coerce")
    wide = wide.sort_index()

    with _LOCK:
        bucket = _alive(_WIDE_CACHE, frame)
        if bucket is None:
            bucket = {}
            _WIDE_CACHE[id(frame)] = (weakref.ref(frame), bucket)
        if field in bucket:
            return bucket[field]
        bucket[field] = wide
        return wide


def _event_timestamps(values: pd.Series) -> pd.Series:
    """公告日、报告期统一成时间戳。8 位数字按 YYYYMMDD 解析。"""
    if pd.api.types.is_numeric_dtype(values):
        text = pd.to_numeric(values, errors="coerce").astype("Int64").astype(str)
        return pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(values, errors="coerce")


def events_to_wide(
    events: pd.DataFrame, index: pd.Index, columns: pd.Index
) -> pd.DataFrame:
    """公告的下一交易日才可见，再前向填充。

    有 end_date 时，同一可见日的多份报表留下较晚的报告期；
    之后披露的更早报告期不覆盖已经可见的更新报告。
    没有 end_date 时，同一可见日按 update_flag 留最后一条。
    """
    out_index = pd.Index(index)
    empty = pd.DataFrame(np.nan, index=out_index, columns=columns, dtype=np.float64)
    if events is None or events.empty:
        return empty
    piece = events.dropna(subset=["value"]).copy()
    if piece.empty:
        return empty
    calendar = pd.Index(pd.to_datetime(out_index).strftime("%Y-%m-%d"))
    cal_ts = pd.to_datetime(calendar)
    ann = _event_timestamps(piece["ann_date"])
    pos = np.full(len(piece), len(calendar), dtype=np.int64)
    known = ann.notna().to_numpy()
    if known.any():
        pos[known] = cal_ts.searchsorted(ann.to_numpy()[known], side="right")
    keep = pos < len(calendar)
    piece = piece.iloc[np.flatnonzero(keep)].copy()
    if piece.empty:
        return empty
    piece["visible"] = calendar.to_numpy()[pos[keep]]
    if "end_date" in piece.columns:
        piece["end_date"] = _event_timestamps(piece["end_date"])
        piece = piece.dropna(subset=["end_date"])
        if piece.empty:
            return empty
        sort_cols = ["ts_code", "end_date", "visible"]
        if "update_flag" in piece.columns:
            sort_cols.append("update_flag")
        piece = piece.sort_values(sort_cols, kind="mergesort")
        piece = piece.drop_duplicates(["ts_code", "end_date", "visible"], keep="last")
        piece = piece.sort_values(["ts_code", "visible", "end_date"], kind="mergesort")
        piece = piece.reset_index(drop=True)
        end_ord = piece["end_date"].astype("int64")
        running = end_ord.groupby(piece["ts_code"], sort=False).cummax()
        piece = piece.loc[end_ord.eq(running)].copy()
        piece = piece.drop_duplicates(["ts_code", "visible"], keep="last")
    else:
        sort_cols = ["ts_code", "visible"]
        if "update_flag" in piece.columns:
            sort_cols.append("update_flag")
        piece = piece.sort_values(sort_cols, kind="mergesort")
        piece = piece.drop_duplicates(["ts_code", "visible"], keep="last")
    if piece.empty:
        return empty
    announced = piece.pivot(index="visible", columns="ts_code", values="value")
    wide = announced.reindex(calendar).ffill()
    wide.index = out_index
    return wide.reindex(columns=columns).astype(np.float64)


def wide_to_long(wide: pd.DataFrame, start_date: Optional[str] = None) -> pd.DataFrame:
    if wide is None or wide.empty:
        return pd.DataFrame(columns=["ts_code", "trade_date", "factor_value"])
    work = wide
    if start_date:
        start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        work = work.loc[work.index >= start]
    stacked = work.stack(future_stack=True).rename("factor_value").reset_index()
    stacked.columns = ["trade_date", "ts_code", "factor_value"]
    stacked["factor_value"] = stacked["factor_value"].replace([np.inf, -np.inf], np.nan)
    stacked = stacked.dropna(subset=["factor_value"])
    return stacked.reset_index(drop=True)


def clear_panel_cache() -> None:
    with _LOCK:
        _FRAME_CACHE.clear()
        _WIDE_CACHE.clear()
