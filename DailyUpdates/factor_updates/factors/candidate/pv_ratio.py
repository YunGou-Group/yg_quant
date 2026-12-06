#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""今日 |(close-open)/vol| / 前10日 |价差和/带符号量|，符号取当日开收。"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from DailyUpdates.factor_updates.base_factor import BaseFactor
from DailyUpdates.factor_updates.day_runtime import pack_symbol_rows, roll, unpack_symbol_rows


def _shift_down(values: np.ndarray) -> np.ndarray:
    """沿时间轴下移一行。打包后的每一列是一只股票，空档不会插进窗口。"""
    out = np.full_like(values, np.nan)
    if values.shape[0] > 1:
        out[1:] = values[:-1]
    return out


class PvRatioFactor(BaseFactor):
    name = "pv_ratio"
    description = (
        "sign(close-open) * |(close-open)/vol| / "
        "|sum(close-open)/sum(sign(close-open)*vol)|[i-10:i-1]"
    )
    dependencies: List[str] = ["open", "close", "vol"]
    role = "alpha"
    stage = "candidate"
    lookback_days = 40

    def calculate(
        self, data: pd.DataFrame, start_date: Optional[str] = None
    ) -> pd.DataFrame:
        df = data[["ts_code", "trade_date", "open", "close", "vol"]].copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values(["ts_code", "trade_date"])

        move = (df["close"] - df["open"]).to_numpy(dtype=np.float64)
        vol = df["vol"].to_numpy(dtype=np.float64)
        signed = np.sign(move) * vol
        starts, ends, packed = pack_symbol_rows(
            df["ts_code"].to_numpy(),
            {"move": move, "signed": signed},
        )
        past_move_w = _shift_down(
            roll(pd.DataFrame(packed["move"]), 10, 10).sum().to_numpy(dtype=np.float64)
        )
        past_sv_w = _shift_down(
            roll(pd.DataFrame(packed["signed"]), 10, 10).sum().to_numpy(dtype=np.float64)
        )
        past_move = unpack_symbol_rows(past_move_w, starts, ends)
        past_sv = unpack_symbol_rows(past_sv_w, starts, ends)
        with np.errstate(divide="ignore", invalid="ignore"):
            today = move / vol
            past = past_move / past_sv
            df["factor_value"] = np.sign(move) * np.abs(today) / np.abs(past)
        bad = (
            (df["vol"] <= 0)
            | (past_sv == 0)
            | (past == 0)
            | ~np.isfinite(df["factor_value"])
        )
        df.loc[bad, "factor_value"] = np.nan

        out = df[["ts_code", "trade_date", "factor_value"]].dropna()
        if start_date:
            start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
            out = out[out["trade_date"] >= start]
        return out.reset_index(drop=True)
