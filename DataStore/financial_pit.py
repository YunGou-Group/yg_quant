"""Announcement-time financial versions. Consumption on the next session is
handled by events_to_wide. Never choose the last version across announcement dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def financial_dates(values):
    """Normalize mixed compact and ISO dates without guessing a column format."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.normalize()
    text = values.astype(str).str.strip().str.replace(r"[-/]", "", regex=True).str[:8]
    return pd.to_datetime(text, format="%Y%m%d", errors="coerce")


def version_events(frame, field, reduce, *, annual=False):
    """Evaluate against a symbol's period dictionary as of each disclosure.

    Reducers receive integer YYYYMMDD keys. A late correction also recomputes
    the latest period. Emit all same-day periods for consumers of event data.
    """
    cols = ["ts_code", "ann_date", "end_date", "value"]
    if frame is None or frame.empty or field not in frame:
        return pd.DataFrame(columns=cols)
    work = frame[["ts_code", "ann_date", "end_date", field]].copy()
    work["ann_date"] = financial_dates(work["ann_date"])
    work["end_date"] = financial_dates(work["end_date"])
    work[field] = pd.to_numeric(work[field], errors="coerce")
    work["flag"] = frame["update_flag"].fillna("").astype(str) if "update_flag" in frame else ""
    work = work.dropna(subset=["ts_code", "ann_date", "end_date", field])
    if annual:
        work = work[work.end_date.dt.month.eq(12) & work.end_date.dt.day.eq(31)]
    work = work.sort_values(["ts_code", "ann_date", "end_date", "flag"], kind="stable")
    work = work.drop_duplicates(["ts_code", "ann_date", "end_date"], keep="last")
    ends = work.end_date
    keys = ends.dt.year * 10000 + ends.dt.month * 100 + ends.dt.day
    dates = {int(k): v for k, v in zip(keys.unique(), ends.unique())}
    rows = []
    previous = None
    for symbol, ann, period, value in zip(work.ts_code, work.ann_date, keys, work[field]):
        if previous != symbol:
            state = {}
            latest = 0
            previous = symbol
        state[period] = value
        latest = max(period, latest)
        for end in ((period,) if period == latest else (period, latest)):
            result = reduce(state, end)
            if result is not None and np.isfinite(result):
                rows.append((symbol, ann, dates[end], float(result)))
    return pd.DataFrame(rows, columns=cols).drop_duplicates(cols[:3], keep="last")


def ttm_events(frame, field):
    def calc(values, end):
        if end % 10000 == 1231:
            return values[end]
        fiscal = (end // 10000 - 1) * 10000 + 1231
        if fiscal in values and end - 10000 in values:
            return values[end] + values[fiscal] - values[end - 10000]
    return version_events(frame, field, calc)
