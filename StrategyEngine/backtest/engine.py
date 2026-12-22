#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按日切 ctx → 策略目标 → T+1 开盘撮合。除权日在开盘成交前入账。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from typing import List, Optional, Sequence, Union

import logging

import numpy as np
import pandas as pd

import trading_costs as rates

from ..fill import Broker, FillReport
from ..holdings import TargetHoldings
from ..portfolio import PortfolioLedger
from ..strategy import Strategy
from .cursor import VisiblePanel
from .executor import OpenFillExecutor
from .panel import PanelStore

_LOG = logging.getLogger("StrategyEngine")
_HOLD_EPS = 1e-9


@dataclass
class EngineResult:
    dates: List[str]
    nav: np.ndarray
    cash: np.ndarray
    weights: np.ndarray
    turnover: np.ndarray
    targets: List[Optional[TargetHoldings]] = field(default_factory=list)
    fills: List[Optional[FillReport]] = field(default_factory=list)
    open_nav: Optional[np.ndarray] = None
    positions: pd.DataFrame = field(default_factory=pd.DataFrame)
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    delist_fees: float = 0.0
    trade_fees: Optional[float] = None
    trade_rows: Optional[List[dict]] = None
    skips: List[dict] = field(default_factory=list)
    fallbacks: List[dict] = field(default_factory=list)
    specific: Optional[pd.DataFrame] = None
    # Compatibility for older reports.
    forced_fills: List[FillReport] = field(default_factory=list)

    def equity(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {"nav": self.nav, "open_nav": self.open_nav, "cash": self.cash, "turnover": self.turnover},
            index=self.dates,
        )
        return frame if self.specific is None else frame.join(self.specific)


class Engine:
    def __init__(
        self,
        panel: PanelStore,
        *,
        executor: Optional[Broker] = None,
        initial_cash: float = 1_000_000.0,
        commission: float = rates.COMMISSION,
        stamp: float = rates.STAMP,
        lot_size: int = 100,
        slippage: float = rates.SLIPPAGE,
        min_commission: float = rates.MIN_COMMISSION,
        delist_mode: str = "zero",
        capture: bool = True,
        dense: bool = True,
    ):
        self.panel = panel
        self.delist_mode = delist_mode
        self.capture = capture
        self.dense = dense and capture
        self.executor = executor or OpenFillExecutor(
            commission=commission,
            stamp=stamp,
            lot_size=lot_size,
            slippage=slippage,
            min_commission=min_commission,
        )
        if executor is None:
            self.executor.symbol_index = panel.symbol_index
        self.initial_cash = float(initial_cash)

    def run(self, strategy: Strategy) -> EngineResult:
        t0 = int(self.panel.active_index)
        n_dates = len(self.panel.dates)
        n_run = n_dates - t0
        n_stocks = len(self.panel.symbols)
        book = PortfolioLedger(self.panel, self.initial_cash, self.delist_mode, capture=self.capture)
        navs, cashes, turnover, open_nav = np.zeros((4, n_run))
        weights = np.zeros((n_run, n_stocks)) if self.dense else np.empty((0, n_stocks))
        targets, skips, fallbacks = [], [], []
        fills = [None] * n_run
        market = self.panel.market
        opens = market["open"]
        closes = market.get("close", opens)
        up, down = market.get("up_limit"), market.get("down_limit")
        view = VisiblePanel(self.panel)
        pending = last_w = None
        record_specific = "risk_benchmark" in market
        if record_specific:
            from .specific import contribution
            daily_specific = [{}]
        for k, t in enumerate(range(t0, n_dates)):
            day = self.panel.dates[t]
            if k % 40 == 0 or k + 1 == n_run:
                _LOG.info("回测 %s/%s  %s", k + 1, n_run, day)
            report = None
            old_fee = book.delist_fees
            expired = book.before_open(day, t, self.panel.dividends.get(day), self.executor)
            px = np.where(expired, np.nan, opens[t])
            if pending is not None:
                report = book.trade(self.executor, pending, self.panel.symbols, px, day,
                                    None if up is None else up[t], None if down is None else down[t])
                if self.dense:
                    fills[k] = report
                if report.nav_before > 0:
                    turnover[k] = report.traded_notional / report.nav_before
            if record_specific and k:
                daily_specific.append(contribution(market, t, pos, navs[k-1], report,
                                                   book.delist_fees - old_fee))
            open_nav[k], _ = book.mark_to_market(px, opening=True)
            value, pos = book.mark_to_market(closes[t])
            navs[k], cashes[k] = value, book.cash
            if self.dense:
                weights[k] = pos
            book.snapshot(day, pos)
            execute_on = self.panel.dates[t + 1] if t + 1 < n_dates else None
            view.reveal(t + 1)
            ctx = view.day_context(t, position=pos, cash=book.cash, value=value, execute_on=execute_on)
            raw = strategy.score(ctx)
            if ctx.model_fallback:
                fallbacks.append({"date": day, "reason": ctx.model_fallback})
            target = self._as_target(raw, day, execute_on, ctx.symbols, n_stocks)
            if self.dense:
                targets.append(None if raw is None else target)
            pending = None
            if target.action == "hold":
                if target.reason:
                    skips.append({"date": day, "reason": target.reason})
                continue
            if execute_on is None:
                continue
            want = target.aligned(self.panel.symbols, index=self.panel.symbol_index)
            # Legacy targets retain retry-on-unfilled and no rebalancing on drift.
            if target.action == "target" and _hold_shares(book.shares, want, last_w):
                continue
            last_w = want
            pending = target

        positions, events = book.frames()
        specific = pd.DataFrame(daily_specific, index=self.panel.dates[t0:]) if record_specific else None
        return EngineResult(dates=list(self.panel.dates[t0:]), specific=specific, nav=navs, cash=cashes,
                            weights=weights, turnover=turnover, targets=targets, fills=fills,
                            open_nav=open_nav, positions=positions, events=events, skips=skips, fallbacks=fallbacks,
                            delist_fees=book.delist_fees, trade_rows=book.trades, trade_fees=book.trade_fees)

    @staticmethod
    def _as_target(
        raw: Union[TargetHoldings, np.ndarray, Sequence[float], None],
        asof: str,
        execute_on: Optional[str],
        symbols: Sequence[str],
        n_stocks: int,
    ) -> TargetHoldings:
        if raw is None:
            return TargetHoldings.from_array(
                asof, execute_on, symbols, np.zeros(n_stocks, dtype=np.float64)
            )
        return Engine._coerce_target(raw, asof, execute_on, symbols)

    @staticmethod
    def _coerce_target(
        raw: Union[TargetHoldings, np.ndarray, Sequence[float]],
        asof: str,
        execute_on: Optional[str],
        symbols: Sequence[str],
    ) -> TargetHoldings:
        if isinstance(raw, TargetHoldings):
            return replace(raw, asof=asof, execute_on=execute_on)
        return TargetHoldings.from_array(asof, execute_on, symbols, np.asarray(raw, dtype=np.float64))


def _hold_shares(shares: np.ndarray, want: np.ndarray, last_w: Optional[np.ndarray]) -> bool:
    """标的集合和目标权重都没变，且已经持有这组股票（或都已空仓）时，不因股价再调仓。"""
    holding = np.asarray(shares, dtype=np.float64) > _HOLD_EPS
    wanted = np.asarray(want, dtype=np.float64) > _HOLD_EPS
    if last_w is None:
        return (not bool(wanted.any())) and (not bool(holding.any()))
    if not np.allclose(want, last_w, atol=1e-12, rtol=0.0):
        return False
    return bool(np.array_equal(holding, wanted))
