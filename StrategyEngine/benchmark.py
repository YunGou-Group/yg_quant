"""Historical index snapshots, shared by allocation and attribution."""
import logging
from typing import Dict, List, Optional, Sequence

import pandas as pd

from DailyUpdates.storage import SQLiteStorage
from .live.codes import to_qmt_code

_LOG = logging.getLogger(__name__)


def constituent_weights(
    storage: SQLiteStorage,
    dates: Sequence[str],
    bench_symbol: Optional[str],
) -> Optional[Dict[str, Dict[str, float]]]:
    codes = _index_code_candidates(bench_symbol)
    frame = pd.DataFrame()
    for code in codes:
        try:
            part = storage.read_index_constituents(
                index_code=code,
                # Include the latest snapshot on or before the initial position date.
                include_previous=True,
                start_date=min(dates).replace("-", ""),
                end_date=max(dates).replace("-", ""),
            )
        except Exception:
            _LOG.warning("读取基准权重失败 %s", code, exc_info=True)
            part = pd.DataFrame()
        if part is not None and not part.empty:
            frame = part
            break
    if frame is None or frame.empty:
        return None
    work = frame.copy()
    work["day"] = pd.to_datetime(work["trade_date"].astype(str)).dt.strftime("%Y-%m-%d")
    work["symbol"] = work["symbol"].astype(str)
    work["weight"] = pd.to_numeric(work["weight"], errors="coerce")
    work = work.dropna(subset=["day", "symbol", "weight"])
    rebalance_days = sorted(work["day"].unique())
    by_day = {
        day: grp.groupby("symbol")["weight"].sum()
        for day, grp in work.groupby("day", sort=True)
    }
    out: Dict[str, Dict[str, float]] = {}
    ptr = last_ptr = -1
    for day in dates:
        while ptr + 1 < len(rebalance_days) and rebalance_days[ptr + 1] <= day:
            ptr += 1
        if ptr < 0:
            continue
        if day == dates[0] or not out or ptr != last_ptr:
            weights = by_day[rebalance_days[ptr]]
            if float(weights.sum()) > 2.0:
                weights = weights / 100.0
            current = {str(sym): float(val) for sym, val in weights.items() if float(val) > 0}
            last_ptr = ptr
        out[day] = current
    return out or None


def _index_code_candidates(symbol: Optional[str]) -> List[str]:
    text = str(symbol or "").strip()
    if not text:
        return ["000300.SH"]
    names = [text]
    body = text[6:] if text.startswith("index_") else text
    qmt = to_qmt_code(body)
    if qmt and qmt not in names:
        names.append(qmt)
    if "000300" in text and "000300.SH" not in names:
        names.append("000300.SH")
    return names
