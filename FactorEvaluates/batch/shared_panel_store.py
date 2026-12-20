#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共享面板：open、远期收益、股票池、风格原料，只加载一次。"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from Universes.catalog import build_mask as build_universe_mask

from ..exposure_engine import (
    NLSIZE_NAME,
    RAW_STYLE_NAMES,
    SIZE_NAME,
    transform_style_arrays,
)
from DataStore import FactorPanelLoader, MarketPanelLoader
from DataStore.returns import ENTRY_LAG
from RiskModel.industry import load_l1_code_panel
from RiskModel.exposure import encode_industries
from RiskModel.regression import Design
from RiskModel.style_returns import StyleReturnEngine
from ..return_calculator import ReturnCalculator
from ..metrics.extra_ic_metrics import DECAY_HORIZONS


class SharedPanelStore:
    def __init__(
        self,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        universe: str = "all",
        horizon: int = 5,
        decay_horizons: Sequence[int] = DECAY_HORIZONS,
        load_style: bool = True,
        load_xt: bool = False,
        xt_full: bool = False,
        style_weighting: Optional[str] = None,
        model_min_obs: int = 20,
        factor_loader: Optional[FactorPanelLoader] = None,
        market_loader: Optional[MarketPanelLoader] = None,
        progress=None,
    ):
        self.factor_loader = factor_loader or FactorPanelLoader()
        self.market_loader = market_loader or MarketPanelLoader()
        self.universe_name = universe
        self.horizon = int(horizon)
        self._say = progress or (lambda *_a, **_k: None)
        self._say("phase", "load_open", 0.02, "加载 open 面板")
        full_open = self.market_loader.load_open()
        if full_open.empty:
            raise ValueError("open 面板为空")
        # 标签需要评价窗之后的开盘。先在完整行情上算远期收益，再按 start/end 切评价日。
        # 不额外 copy：ReturnCalculator 内部会 copy，避免峰值翻倍。
        full_open.index = pd.to_datetime(full_open.index).strftime("%Y-%m-%d")
        self._say("phase", "fwd_ret", 0.08, "计算远期收益")
        # ic_decay 对主 horizon 标签做 lag；ic_20 另算 20 日累计远期收益
        _ = decay_horizons
        from ..metrics.hold_ic_metrics import HOLD_HORIZON

        wanted = {int(horizon), int(HOLD_HORIZON)}
        calc = ReturnCalculator(full_open, lru_size=max(1, len(wanted)))
        eval_open = full_open
        if start:
            eval_open = eval_open.loc[eval_open.index >= start]
        if end:
            eval_open = eval_open.loc[eval_open.index <= end]
        if eval_open.empty:
            raise ValueError("日期切片后 open 面板为空")
        self.dates = list(eval_open.index)
        # 组合初筛只用主 horizon 的 RankIC 和分组收益。记录这些标签能用到的最后行情日。
        last_exit = full_open.index.get_loc(self.dates[-1]) + ENTRY_LAG + self.horizon
        self.primary_label_end = str(full_open.index[min(last_exit, len(full_open) - 1)])
        self.symbols = [str(c) for c in eval_open.columns]
        self.open = eval_open.to_numpy(dtype=np.float32)
        self.fwd: Dict[int, np.ndarray] = {}
        for n in sorted(wanted):
            panel = calc.get(n).reindex(index=eval_open.index, columns=eval_open.columns)
            self.fwd[n] = panel.to_numpy(dtype=np.float32)
            del panel
        del calc
        self._say("phase", "universe", 0.12, "股票池 mask")
        mask_full = build_universe_mask(
            universe,
            full_open.index,
            full_open.columns,
            full_open,
            self.market_loader.storage,
        )
        mask_df = mask_full.reindex(index=eval_open.index, columns=eval_open.columns)
        self.mask = mask_df.fillna(False).to_numpy(dtype=bool)
        self.source_stocks = len(self.symbols)
        # Keep a stable symbol axis across dates (including historical constituents).
        # An empty universe retains its original shape for missing-data diagnostics.
        active = self.mask.any(axis=0)
        if active.any() and not active.all():
            eval_open = eval_open.loc[:, active]
            self.symbols = [str(c) for c in eval_open.columns]
            self.mask = np.ascontiguousarray(self.mask[:, active])
            self.open = eval_open.to_numpy(dtype=np.float32)
            self.fwd = {n: np.ascontiguousarray(a[:, active]) for n, a in self.fwd.items()}
            self._say("phase", "universe_columns", 0.16,
                      f"评估期内曾入池股票 {len(self.symbols)}/{self.source_stocks}")
        del mask_full
        self.style: Dict[str, np.ndarray] = {}
        self.x_t: Optional[np.ndarray] = None
        self.x_names: List[str] = []
        self.industry_ids = None
        self.market_fits = None
        if load_style:
            self._say("phase", "style", 0.18, "读取风格 Bin")
            loaded = self.factor_loader.load_many(
                RAW_STYLE_NAMES, start_date=self.dates[0], end_date=self.dates[-1], symbols=self.symbols
            )
            for name, panel in loaded.items():
                if panel is None or panel.empty:
                    continue
                aligned = panel.copy(deep=False)
                aligned.index = pd.to_datetime(aligned.index).strftime("%Y-%m-%d")
                aligned = aligned.reindex(index=eval_open.index, columns=eval_open.columns)
                self.style[name] = aligned.to_numpy(dtype=np.float32)
                del aligned
            del loaded
            raw_style = dict(self.style)
            if "style_size" in raw_style:
                self._say("phase", "style_z", 0.2, "股票池上标准化风格（聚宽口径）")
                self.style = transform_style_arrays(raw_style, self.mask, dtype=np.float32)
                # Retain raw log-cap only for weighting, never use winsorized z-scores.
                raw_style = {SIZE_NAME: raw_style[SIZE_NAME]}
            if load_xt and "style_size" in raw_style:
                self._assemble_x_t(eval_open.index, eval_open.columns, xt_full)
                if style_weighting:
                    self._estimate_market(raw_style[SIZE_NAME], style_weighting, model_min_obs)
            elif load_xt:
                self._say("phase", "x_t_skip", 0.22, "需要 X_T 但缺少 style_size，已跳过")
            del raw_style
        # open 全表只为算远期/股票池服务；numpy 面板建好后丢掉 pandas 缓存
        self.market_loader._field_panels.clear()
        del full_open, eval_open, mask_df

    def _assemble_x_t(self, dates, symbols, full):
        names = [SIZE_NAME, NLSIZE_NAME, *(k for k in RAW_STYLE_NAMES[1:] if k in self.style)]
        self.x_names = ["intercept", *names]
        self.x_t = np.empty((*self.mask.shape, len(self.x_names)), np.float32)
        self.x_t[:, :, 0] = 1
        for j, name in enumerate(names, 1):
            self.x_t[:, :, j] = self.style[name]
            self.style[name] = self.x_t[:, :, j]
        if full:
            codes, labels = load_l1_code_panel(self.market_loader.storage, dates, symbols)
            self.industry_ids, industries, _, _ = encode_industries(codes, self.mask, labels)
            self.x_names.extend(industries)
        self._say("phase", "x_t_done", 0.23, f"风格矩阵 {self.x_t.shape}，模型列 {len(self.x_names)}")

    def _estimate_market(self, size, weighting, min_obs):
        """Small date × (coefficients + diagnostics) cache shared across all batches."""
        engine = StyleReturnEngine(min_obs, weighting)
        self._say("phase", "style_returns", 0.24, "估计市场风格与行业收益")
        self.market_fits = np.empty((len(self.dates), len(self.x_names) + 3))
        for t, rows in enumerate(self.mask):
            x = self.x_t[t, rows].astype(float)
            ids = None if self.industry_ids is None else self.industry_ids[t, rows]
            design = Design(x, ids, len(self.x_names) - x.shape[1])
            weights = np.exp(np.clip(size[t, rows].astype(float), -40., 40.))
            fit = engine.fit_day(design, self.fwd[self.horizon][t, rows].astype(float), weights)
            self.market_fits[t, :-3] = fit.coefficients
            self.market_fits[t, -3:] = fit.count, fit.rank, fit.columns

    def barra_day(self, date_i: int, row_mask: np.ndarray) -> Optional[np.ndarray]:
        if not self.style:
            return None
        cols = []
        for name in RAW_STYLE_NAMES:
            arr = self.style.get(name)
            if arr is None:
                cols.append(np.full(int(row_mask.sum()), np.nan, dtype=np.float64))
            else:
                cols.append(arr[date_i, row_mask].astype(np.float64, copy=False))
        return np.column_stack(cols)

    def size_day(self, date_i: int, row_mask: np.ndarray) -> Optional[np.ndarray]:
        arr = self.style.get("style_size")
        if arr is None:
            return None
        return arr[date_i, row_mask].astype(np.float64, copy=False)
