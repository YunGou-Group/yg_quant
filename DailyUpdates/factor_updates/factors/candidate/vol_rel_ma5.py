#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""近3日均量/此前20日均量 * (-x)；x = sinh(k·u)，u 为近 100 日高低位。"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from DailyUpdates.factor_updates.base_factor import BaseFactor
from DailyUpdates.factor_updates.day_runtime import (
    pack_symbol_rows,
    scan_vol_rel_ma5,
    unpack_symbol_rows,
)


class VolRelMa5Factor(BaseFactor):
    name = "vol_rel_ma5"
    description = (
        "近3日均量/此前20日均量 * (-x)；"
        "u=2*(close-min100)/(max100-min100)-1，x=sinh(1.5·u)"
    )
    dependencies: List[str] = ["vol", "close"]
    role = "alpha"
    stage = "candidate"
    lookback_days = 180

    def calculate(
        self, data: pd.DataFrame, start_date: Optional[str] = None
    ) -> pd.DataFrame:
        df = data[["ts_code", "trade_date", "vol", "close"]].copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values(["ts_code", "trade_date"])
        starts, ends, packed = pack_symbol_rows(
            df["ts_code"].to_numpy(),
            {"vol": df["vol"].to_numpy(), "close": df["close"].to_numpy()},
        )
        scanned = scan_vol_rel_ma5(packed["vol"], packed["close"])
        df["factor_value"] = unpack_symbol_rows(scanned, starts, ends)

        out = df[["ts_code", "trade_date", "factor_value"]].dropna()
        if start_date:
            start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
            out = out[out["trade_date"] >= start]
        return out.reset_index(drop=True)
