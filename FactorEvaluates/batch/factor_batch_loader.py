#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按批读取因子，对齐到共享日期/股票轴。"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from DataStore import FactorPanelLoader
from .shared_panel_store import SharedPanelStore


class FactorBatchLoader:
    def __init__(self, store: SharedPanelStore, loader: FactorPanelLoader, batch_size: int = 32):
        self.store = store
        self.loader = loader
        self.batch_size = max(1, int(batch_size))

    def chunks(self, names: Sequence[str]) -> List[List[str]]:
        return [
            list(names[i : i + self.batch_size])
            for i in range(0, len(names), self.batch_size)
        ]

    def load_cube(self, chunk: Sequence[str]) -> np.ndarray:
        cube = np.empty((len(self.store.dates), len(self.store.symbols), len(chunk)), np.float32)
        self.fill_cube(chunk, cube)
        return cube

    def fill_cube(self, chunk: Sequence[str], cube: np.ndarray) -> None:
        """Write directly into the caller's private or shared buffer."""
        dates, symbols = self.store.dates, self.store.symbols
        if cube.shape != (len(dates), len(symbols), len(chunk)):
            raise ValueError("因子立方和目标轴不一致")
        date_index, symbol_index = pd.Index(dates), pd.Index(symbols)
        for offset in range(0, len(chunk), self.read_width):
            names = chunk[offset:offset + self.read_width]
            panels = self.loader.load_many(
                names, start_date=dates[0], end_date=dates[-1], symbols=symbols
            )
            for j, name in enumerate(names, offset):
                panel = panels.get(name)
                if panel is None or panel.empty:
                    cube[:, :, j] = np.nan
                    continue
                if not (panel.index.equals(date_index) and panel.columns.equals(symbol_index)):
                    panel = panel.copy(deep=False)
                    if not panel.index.equals(date_index):
                        panel.index = pd.to_datetime(panel.index).strftime("%Y-%m-%d")
                    panel.columns = panel.columns.map(str)
                    panel = panel.reindex(index=date_index, columns=symbol_index)
                cube[:, :, j] = panel.to_numpy(dtype=np.float32, copy=False)
            del panels, panel

    @property
    def read_width(self):
        # Retain vectorized I/O for short windows. Bound the staging buffer on long runs.
        panel_bytes = len(self.store.dates) * len(self.store.symbols) * 4
        return max(1, min(self.batch_size, (96 << 20) // max(1, panel_bytes)))

    def iter_batches(
        self, names: Sequence[str]
    ) -> Iterable[Tuple[List[str], np.ndarray]]:
        for chunk in self.chunks(names):
            yield chunk, self.load_cube(chunk)
