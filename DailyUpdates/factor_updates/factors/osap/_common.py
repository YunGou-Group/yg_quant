#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OSAP 因子共用的日期、加总与事件表工具。"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from DailyUpdates.factor_updates.factors._shared_panel import events_to_wide

YUAN_PER_WAN = 10000.0


def to_datetime(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce")
    text = values.astype(str).str.replace(r"\D", "", regex=True).str.slice(0, 8)
    return pd.to_datetime(text, format="%Y%m%d", errors="coerce")


def shift_year(dates: pd.Series, years: int) -> pd.Series:
    """报告期加减整年。12-31、03-31、06-30、09-30 不会撞上闰日。"""
    year = dates.dt.year + years
    return pd.to_datetime(
        {"year": year, "month": dates.dt.month, "day": dates.dt.day},
        errors="coerce",
    )


def column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=np.float64)
    return pd.to_numeric(frame[name], errors="coerce")


def sum_present(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    """相加。全部缺失时保持缺失，否则把缺项当 0。"""
    parts = [column(frame, name) for name in names]
    stacked = pd.concat(parts, axis=1)
    present = stacked.notna().any(axis=1)
    total = stacked.fillna(0.0).sum(axis=1)
    return total.where(present)


def events_from_values(
    frame: pd.DataFrame, values: pd.Series
) -> pd.DataFrame:
    keep = np.isfinite(pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64))
    out = frame.loc[keep, ["ts_code", "ann_date", "end_date"]].copy()
    out["value"] = pd.to_numeric(values, errors="coerce").loc[keep].to_numpy()
    return out


def pit_events(
    events: pd.DataFrame, index: pd.Index, columns: pd.Index
) -> pd.DataFrame:
    if events is None or events.empty:
        return pd.DataFrame(np.nan, index=index, columns=columns, dtype=np.float64)
    return events_to_wide(events, index, columns)


def empty_wide(index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=columns, dtype=np.float64)


def finite(values: pd.Series) -> pd.Series:
    number = pd.to_numeric(values, errors="coerce")
    return number.where(np.isfinite(number.to_numpy(dtype=np.float64)))


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    out = num / den
    return out.where(den.notna() & den.ne(0) & np.isfinite(out.to_numpy(dtype=np.float64)))


def has_names(frame: pd.DataFrame, names: Iterable[str]) -> bool:
    return any(name in frame.columns for name in names)


def optional_text(value: Optional[object]) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "nat"}:
        return ""
    return text


def merge_asof_by_code(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: str,
    right_on: str,
) -> pd.DataFrame:
    """按股票做 as-of。时间键必须整体单调，不能先按代码再按时间排。"""
    if left.empty or right.empty:
        return left.iloc[0:0]
    lhs = left.dropna(subset=[left_on, "ts_code"]).copy()
    rhs = right.dropna(subset=[right_on, "ts_code"]).copy()
    if lhs.empty or rhs.empty:
        return left.iloc[0:0]
    lhs["ts_code"] = lhs["ts_code"].astype(str)
    rhs["ts_code"] = rhs["ts_code"].astype(str)
    lhs[left_on] = pd.to_datetime(lhs[left_on], errors="coerce").astype("datetime64[ns]")
    rhs[right_on] = pd.to_datetime(rhs[right_on], errors="coerce").astype("datetime64[ns]")
    lhs = lhs.dropna(subset=[left_on]).sort_values(
        [left_on, "ts_code"], kind="mergesort"
    )
    rhs = rhs.dropna(subset=[right_on]).sort_values(
        [right_on, "ts_code"], kind="mergesort"
    )
    rhs = rhs.drop_duplicates(["ts_code", right_on], keep="last")
    rhs = rhs.sort_values(right_on, kind="mergesort")
    if lhs.empty or rhs.empty:
        return left.iloc[0:0]
    return pd.merge_asof(
        lhs,
        rhs,
        left_on=left_on,
        right_on=right_on,
        by="ts_code",
        direction="backward",
    )
