#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按因子 bin 的变长行，把单个因子展开成筛选用的日期×股票矩阵。

轴（日历、上市、退市）只整理一次。之后每个因子只读自己的 float32 载荷，
不把全库同时留在内存里，也不逐日用 Python 重算上市掩码。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from DailyUpdates.storage.bin_storage import (
    BinStorage,
    _parse_layout,
    normalize_symbol,
)


@dataclass
class ScatterPlan:
    """每个信号日：变长行里的来源下标，以及要写入的输出列。"""

    day_index: np.ndarray
    listed_counts: np.ndarray
    src: list
    dest: list
    n_dates: int
    n_symbols: int


def build_plan(
    calendar: Sequence[str],
    columns: Sequence,
    delist: Dict[int, str],
    out_dates: Sequence[str],
    out_symbols: Sequence[str],
) -> ScatterPlan:
    """把因子列轴映射到输出面板。未上市或已退市的位置留空。"""
    n_cols = len(columns)
    list_ord = np.fromiter((_ymd(col.list_date) for col in columns), dtype=np.int32, count=n_cols)
    delist_ord = np.full(n_cols, 99_991_231, dtype=np.int32)
    for slot, day in delist.items():
        slot_i = int(slot)
        if 0 <= slot_i < n_cols:
            delist_ord[slot_i] = _ymd(day)
    dest_of = np.full(n_cols, -1, dtype=np.int32)
    output_index = {}
    for pos, symbol in enumerate(out_symbols):
        output_index.setdefault(normalize_symbol(symbol), pos)
    for pos, col in enumerate(columns):
        found = output_index.get(col.symbol)
        if found is not None:
            dest_of[pos] = found
    calendar_index = {str(day): pos for pos, day in enumerate(calendar)}
    n_dates = len(out_dates)
    day_index = np.full(n_dates, -1, dtype=np.int32)
    listed_counts = np.zeros(n_dates, dtype=np.int32)
    src: List[np.ndarray] = []
    dest: List[np.ndarray] = []
    for row, day in enumerate(out_dates):
        day_i = calendar_index.get(str(day), -1)
        day_index[row] = day_i
        if day_i < 0:
            src.append(np.empty(0, dtype=np.int32))
            dest.append(np.empty(0, dtype=np.int32))
            continue
        day_ord = _ymd(day)
        listed = (list_ord <= day_ord) & (day_ord < delist_ord)
        listed_counts[row] = int(listed.sum())
        packed = np.cumsum(listed, dtype=np.int32) - 1
        keep = listed & (dest_of >= 0)
        src.append(packed[keep])
        dest.append(dest_of[keep])
    return ScatterPlan(
        day_index=day_index,
        listed_counts=listed_counts,
        src=src,
        dest=dest,
        n_dates=n_dates,
        n_symbols=len(out_symbols),
    )


def expand_payload(
    payload: np.ndarray,
    indptr: np.ndarray,
    plan: ScatterPlan,
    n_days: int,
) -> np.ndarray:
    """把一条变长 float32 载荷摊成 ``(日期, 股票)``。行宽对不上就拒绝。"""
    out = np.full((plan.n_dates, plan.n_symbols), np.nan, dtype=np.float32)
    pointer = np.asarray(indptr)
    for row, day_i in enumerate(plan.day_index):
        day_i = int(day_i)
        if day_i < 0 or day_i >= int(n_days):
            continue
        start = int(pointer[day_i])
        width = int(pointer[day_i + 1] - start)
        if width != int(plan.listed_counts[row]):
            raise ValueError(f"第 {day_i} 天行宽 {width} 与仍上市 {int(plan.listed_counts[row])} 不一致")
        source = plan.src[row]
        if source.size == 0:
            continue
        out[row, plan.dest[row]] = payload[start : start + width][source]
    return out


class FactorStore:
    """一次筛选共享的因子库。``open`` 之后 ``read`` 每次只展开一个因子。"""

    def __init__(self, root: Optional[str] = None):
        if root is None:
            from yg_quant_repo import default_factor_dir

            root = str(default_factor_dir())
        self.storage = BinStorage(root)
        self._plans: Dict[tuple, ScatterPlan] = {}
        self._calendar: Sequence[str] = ()
        self._columns: Sequence = ()
        self._delist_lines: Sequence[str] = ()
        self._dates: Sequence[str] = ()
        self._symbols: Sequence[str] = ()
        self._blocked: Optional[np.ndarray] = None
        self._verified: set = set()
        self._lock = threading.Lock()

    def list_names(self) -> list:
        return self.storage.list_stored_factor_names()

    def open(self, dates: Sequence[str], symbols: Sequence[str], blocked: Optional[np.ndarray] = None) -> None:
        self._calendar = self.storage.read_calendar()
        self._columns = self.storage.read_columns()
        self._delist_lines = self.storage._delist_lines()
        self._dates = [str(day) for day in dates]
        self._symbols = [str(symbol) for symbol in symbols]
        self._blocked = None if blocked is None else np.asarray(blocked, dtype=bool)
        self._plans = {}
        self._verified.clear()
        if self._blocked is not None and self._blocked.shape != (len(self._dates), len(self._symbols)):
            raise ValueError("股票池掩码形状与信号面板不一致")

    def read(self, name: str) -> np.ndarray:
        if not self._dates:
            raise RuntimeError("因子库还没有按信号区间打开")
        layout = self._layout(name)
        signature = (
            int(layout.n_days),
            int(layout.n_columns),
            int(layout.n_delist),
            bytes(layout.calendar_hash),
            bytes(layout.columns_hash),
            bytes(layout.delist_hash),
        )
        with self._lock:
            if signature not in self._verified:
                self.storage._verify_axis_hashes(layout, self._calendar, self._columns, self._delist_lines)
                self._verified.add(signature)
        plan = self._plan_for(int(layout.n_columns), int(layout.n_delist))
        payload = self._payload(name, int(layout.n_floats))
        values = expand_payload(payload, layout.indptr, plan, int(layout.n_days))
        if self._blocked is not None:
            values[self._blocked] = np.nan
        return values

    def _plan_for(self, n_columns: int, n_delist: int) -> ScatterPlan:
        key = (int(n_columns), int(n_delist))
        with self._lock:
            cached = self._plans.get(key)
            if cached is not None:
                return cached
            columns = list(self._columns[:n_columns])
            delist: Dict[int, str] = {}
            for line in self._delist_lines[:n_delist]:
                slot_text, day = line.split("\t", 1)
                delist[int(slot_text)] = day
            plan = build_plan(self._calendar, columns, delist, self._dates, self._symbols)
            self._plans[key] = plan
            return plan

    def _layout(self, name: str):
        _f32, layout_path = self.storage._factor_paths(name)
        if not layout_path.is_file():
            raise ValueError(f"因子 {name} 没有 layout")
        return _parse_layout(layout_path.read_bytes())

    def _payload(self, name: str, n_floats: int) -> np.ndarray:
        f32_path, _layout = self.storage._factor_paths(name)
        if not f32_path.is_file():
            raise ValueError(f"因子 {name} 缺少 .f32")
        size = f32_path.stat().st_size // 4
        if size < n_floats:
            raise ValueError(f"因子 {name} 载荷 {size} 短于 {n_floats}")
        if not n_floats:
            return np.empty(0, dtype="<f4")
        # 只访问搜索窗口内的变长行，忽略尚未发布的尾部。
        return np.memmap(f32_path, dtype="<f4", mode="r", shape=(n_floats,))


def _ymd(value: object) -> int:
    text = str(value)
    return int(text[0:4]) * 10000 + int(text[5:7]) * 100 + int(text[8:10])
