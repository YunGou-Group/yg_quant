"""全量因子打包。只处理已对齐的轴和数值，不访问文件或因子引擎。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PackedFactor:
    values: np.ndarray
    rows: int
    min_date: str
    last_valid_date: Optional[str]


class PackingPlan:
    """同一批因子共享上市掩码和行偏移，按 [上市日, 退市日) 排列。"""

    block_days = 64
    block_rows = 250_000

    def __init__(self, days, symbols, listed, delisted):
        self.days = pd.Index(days)
        self.symbols = pd.Index(symbols)
        start = self.days.searchsorted(listed)
        stop = self.days.searchsorted(delisted)
        self.active = np.empty((len(days), len(symbols)), dtype=bool)
        for i in range(0, len(days), self.block_days):
            block = self.active[i:i + self.block_days]
            day = np.arange(i, i + len(block))[:, None]
            block[:] = (start <= day) & (day < stop)
        self.indptr = np.zeros(len(days) + 1, dtype=np.int64)
        np.cumsum(self.active.sum(axis=1), out=self.indptr[1:])

    def unpack(self, values, published_days, wanted=None):
        """Inverse of pack_panel. Unpublished rows remain missing."""
        keep = self.symbols.isin(wanted) if wanted is not None else np.ones(len(self.symbols), bool)
        symbols = self.symbols[keep]
        out = np.full((len(self.days), len(symbols)), np.nan, dtype=np.float32)
        if len(values) != self.indptr[published_days]:
            raise ValueError("发布载荷长度与上市掩码不一致")
        if keep.all():
            out[:published_days][self.active[:published_days]] = values
        elif keep.any():
            for i in range(0, published_days, self.block_days):
                stop = min(i + self.block_days, published_days)
                block = np.full((stop - i, len(self.symbols)), np.nan, dtype=np.float32)
                block[self.active[i:stop]] = values[self.indptr[i]:self.indptr[stop]]
                out[i:stop] = block[:, keep]
        return pd.DataFrame(out, index=self.days, columns=symbols)

    def pack_long(self, frame: pd.DataFrame) -> Optional[PackedFactor]:
        """规范长表快路径。非标准输入交给原有校验和归一化流程。"""
        if frame.empty:
            return self._empty()
        if frame["factor_value"].dtype.kind not in "biuf":
            return None
        # 不要求输入按日期排序。相同坐标保留最后一行，含跨块覆盖和 NaN。
        dense = np.full(self.active.shape, np.nan, dtype=np.float32)
        first = len(self.days) - 1
        for i in range(0, len(frame), self.block_rows):
            block = frame.iloc[i:i + self.block_rows]
            d = self.days.get_indexer(block["trade_date"])
            s = self.symbols.get_indexer(block["ts_code"])
            if (d < 0).any() or (s < 0).any():
                return None
            first = min(first, int(d.min()))
            pos = d * len(self.symbols) + s
            keep = ~pd.Index(pos).duplicated(keep="last")
            x = block["factor_value"].to_numpy(dtype=np.float64, na_value=np.nan)
            valid = np.isfinite(x)
            if np.any(valid & (np.abs(x) > np.finfo(np.float32).max)):
                return None
            dense.ravel()[pos[keep]] = np.where(valid, x, np.nan)[keep]
        result = self.pack_panel(pd.DataFrame(dense, index=self.days, columns=self.symbols))
        # 长表即使首日全部缺失，也保留显式输入的起点。
        return PackedFactor(result.values, result.rows, self.days[first], result.last_valid_date)

    def _empty(self) -> PackedFactor:
        return PackedFactor(np.full(self.indptr[-1], np.nan, dtype="<f4"),
                            0, self.days[-1], None)

    def pack_panel(self, panel: pd.DataFrame) -> PackedFactor:
        """按日期小块重排，避免为全部历史创建长表或整张对齐副本。"""
        if panel.empty:
            return self._empty()
        if not panel.index.is_unique or not panel.columns.is_unique:
            raise ValueError("因子宽表的日期和股票必须唯一")
        dates = self.days.get_indexer(panel.index)
        slots = self.symbols.get_indexer(panel.columns)
        # 指定重建起点时，回看区间内已退市的证券可能只留下全空列。
        # 和长表 dropna 一致，允许丢弃这些列，不能静默丢弃有效值。
        if (slots < 0).any():
            missing = panel.iloc[:, slots < 0]
            if not np.isfinite(missing.to_numpy(dtype=np.float64, na_value=np.nan)).any():
                panel = panel.iloc[:, slots >= 0]
                slots = slots[slots >= 0]
        if (dates < 0).any() or (slots < 0).any():
            raise ValueError("因子宽表包含未对齐的日期或股票")
        out = np.full(self.indptr[-1], np.nan, dtype="<f4")
        counts = np.zeros(len(self.days), dtype=np.int64)
        ordered = panel.columns.equals(self.symbols)
        for i in range(0, len(panel), self.block_days):
            d = dates[i:i + self.block_days]
            x = panel.iloc[i:i + len(d)].to_numpy(dtype=np.float64, na_value=np.nan)
            valid = np.isfinite(x)
            # 元数据沿用旧长表的口径，在上市掩码过滤之前计数。
            counts[d] = valid.sum(axis=1)
            if not valid.all():
                x = np.where(valid, x, np.nan)
            if not ordered:
                aligned = np.full((len(d), len(self.symbols)), np.nan, dtype="<f4")
                aligned[:, slots] = x
                x = aligned
            if d[-1] - d[0] == len(d) - 1 and (np.diff(d) == 1).all():
                a, b = d[0], d[-1] + 1
                out[self.indptr[a]:self.indptr[b]] = x[self.active[a:b]]
            else:
                for day, row in zip(d, x):
                    out[self.indptr[day]:self.indptr[day + 1]] = row[self.active[day]]
        valid_days = np.flatnonzero(counts)
        return PackedFactor(
            out, int(counts.sum()),
            self.days[valid_days[0]] if valid_days.size else self.days[-1],
            self.days[valid_days[-1]] if valid_days.size else None,
        )
