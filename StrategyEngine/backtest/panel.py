#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预加载 open/close/因子/股票池，按日 O(1) 切片。不装评估用远期收益。"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import logging
import numpy as np
import pandas as pd

from Universes.catalog import build_mask as build_universe_mask
from Universes.rules import delist_on, iso_day

from DataStore import FactorPanelLoader, MarketPanelLoader

from ..context import DayContext
from .dividend import DividendBook, load_dividend_schedule


def _align(panel, reference):
    if not panel.index.equals(reference.index):
        panel = panel.copy(deep=False)
        panel.index = pd.to_datetime(panel.index).strftime("%Y-%m-%d")
    if not panel.index.equals(reference.index) or not panel.columns.equals(reference.columns):
        return panel.reindex(index=reference.index, columns=reference.columns)
    return panel


class PanelStore:
    def __init__(
        self,
        *,
        dates: Sequence[str],
        symbols: Sequence[str],
        market: Mapping[str, np.ndarray],
        mask: np.ndarray,
        factors: Optional[Mapping[str, np.ndarray]] = None,
        active_start: Optional[str] = None,
        delist_on: Optional[Sequence[str]] = None,
        dividends: Optional[DividendBook] = None,
    ):
        self.dates = [str(d) for d in dates]
        self.symbols = [str(s) for s in symbols]
        n_dates = len(self.dates)
        n_stocks = len(self.symbols)
        self.market: Dict[str, np.ndarray] = {}
        for name, arr in market.items():
            panel = np.asarray(arr, dtype=np.float64)
            if panel.shape != (n_dates, n_stocks):
                raise ValueError(f"行情 {name} 形状 {panel.shape}，期望 {(n_dates, n_stocks)}")
            self.market[str(name)] = panel
        if "open" not in self.market:
            raise ValueError("PanelStore 必须包含 open")
        self.factors: Dict[str, np.ndarray] = {}
        for name, arr in (factors or {}).items():
            # Preserve the on-disk float32 factor precision. Custom float64 inputs stay exact.
            panel = np.asarray(arr)
            if panel.dtype not in (np.float32, np.float64):
                panel = panel.astype(np.float64)
            if panel.shape != (n_dates, n_stocks):
                raise ValueError(f"因子 {name} 形状 {panel.shape}，期望 {(n_dates, n_stocks)}")
            self.factors[str(name)] = panel
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (n_dates, n_stocks):
            raise ValueError(f"mask 形状 {mask_arr.shape}，期望 {(n_dates, n_stocks)}")
        self.mask = mask_arr
        if delist_on is None:
            self.delist_on = np.full(n_stocks, "", dtype="U10")
        else:
            arr = np.asarray(list(delist_on), dtype="U10").reshape(-1)
            if arr.size != n_stocks:
                raise ValueError(f"delist_on 长度 {arr.size}，期望 {n_stocks}")
            self.delist_on = arr
        self.symbol_index = {symbol: i for i, symbol in enumerate(self.symbols)}
        self._index = {date: i for i, date in enumerate(self.dates)}
        self.active_start = str(active_start) if active_start else (self.dates[0] if self.dates else "")
        self.active_index = 0
        if self.dates and self.active_start:
            for i, date in enumerate(self.dates):
                if date >= self.active_start:
                    self.active_index = i
                    break
            else:
                raise ValueError(f"面板没有 {self.active_start} 及之后的交易日")
        self.dividends: DividendBook = dict(dividends or {})
        self.splits = {}

    @property
    def run_dates(self) -> List[str]:
        """净值 / 调仓日历，不含 allocator 预热段。"""
        return self.dates[self.active_index :]

    @classmethod
    def from_arrays(
        cls,
        dates: Sequence[str],
        symbols: Sequence[str],
        *,
        open: np.ndarray,
        close: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        factors: Optional[Mapping[str, np.ndarray]] = None,
        extra_market: Optional[Mapping[str, np.ndarray]] = None,
        active_start: Optional[str] = None,
        delist_on: Optional[Sequence[str]] = None,
        dividends: Optional[DividendBook] = None,
    ) -> "PanelStore":
        market: Dict[str, np.ndarray] = {"open": np.asarray(open, dtype=np.float64)}
        if close is not None:
            market["close"] = np.asarray(close, dtype=np.float64)
        for name, arr in (extra_market or {}).items():
            market[str(name)] = np.asarray(arr, dtype=np.float64)
        n_dates, n_stocks = market["open"].shape
        if mask is None:
            mask = np.isfinite(market["open"])
        return cls(
            dates=dates,
            symbols=symbols,
            market=market,
            mask=mask,
            factors=factors,
            active_start=active_start,
            delist_on=delist_on,
            dividends=dividends,
        )

    @classmethod
    def load(
        cls,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        universe: str = "all",
        factors: Optional[Sequence[str]] = None,
        market_fields: Sequence[str] = ("close", "up_limit", "down_limit"),
        warmup: int = 0,
        market_loader: Optional[MarketPanelLoader] = None,
        factor_loader: Optional[FactorPanelLoader] = None,
        adjust: Optional[str] = None,
        asset_class: str = "stock",
        compact: bool = False,
        specific_benchmark: Optional[str] = None,
    ) -> "PanelStore":
        kind = str(asset_class or "stock").strip().lower()
        if specific_benchmark:
            if kind != "stock":
                raise ValueError("特异收益仅支持股票")
            from RiskModel.exposure import RAW_STYLE_NAMES
            factors = list(dict.fromkeys([*(factors or ()), *RAW_STYLE_NAMES]))
            compact = False  # Risk regression and benchmark need the whole market.
        if kind in {"etf", "fund"}:
            return cls._load_etf(
                start=start,
                end=end,
                market_fields=market_fields,
                warmup=warmup,
                market_loader=market_loader,
            )
        market_loader = market_loader or MarketPanelLoader()
        log = logging.getLogger("StrategyEngine")
        exec_adjust = "none" if adjust is None else str(adjust).strip().lower()
        if exec_adjust != "none":
            raise ValueError("股票成交与估值必须使用原价，请通过 ctx.history 选择研究价格")
        log.info("成交价未复权 adjust=%s（因子 bin 仍按其计算口径）", exec_adjust)
        fetch_start = _warmup_start(market_loader, start, warmup)
        if warmup and fetch_start != start:
            log.info("预热 %s 个交易日，加载 %s ~ %s，回测从 %s 起", warmup, fetch_start or "库起点", end or "库终点", start)
        else:
            log.info("加载 open %s ~ %s", start or "库起点", end or "库终点")
        requested_market = list(dict.fromkeys(["open", "close", "adj_factor", *market_fields]))
        loaded_market = market_loader.load_fields(
            requested_market,
            start_date=fetch_start,
            end_date=end,
            adjust=exec_adjust,
        )
        open_panel = loaded_market["open"]
        if open_panel.empty:
            raise ValueError("open 面板为空")
        open_panel = open_panel.copy(deep=False)
        open_panel.index = pd.to_datetime(open_panel.index).strftime("%Y-%m-%d")
        if fetch_start:
            open_panel = open_panel.loc[open_panel.index >= fetch_start]
        if end:
            open_panel = open_panel.loc[open_panel.index <= end]
        if open_panel.empty:
            raise ValueError("指定区间内没有交易日")
        if start and not (open_panel.index >= start).any():
            raise ValueError(f"预热后仍没有 {start} 及之后的交易日")
        dates = [str(d) for d in open_panel.index]
        symbols = [str(c) for c in open_panel.columns]
        log.info("交易日 %s 天 × 股票 %s 只", len(dates), len(symbols))
        market: Dict[str, np.ndarray] = {
            "open": open_panel.to_numpy(dtype=np.float64),
        }
        extra_names = requested_market[1:]
        for name in extra_names:
            log.info("加载 %s", name)
            panel = loaded_market.get(name)
            if panel is None or panel.empty:
                if name in {"close", "adj_factor"}:
                    raise ValueError(f"股票回测缺少必要行情 {name}")
                log.warning("行情字段 %s 为空，跳过", name)
                continue
            aligned = _align(panel, open_panel)
            market[name] = aligned.to_numpy(dtype=np.float64)
        log.info("构建股票池 mask")
        mask_frame = build_universe_mask(
            universe,
            open_panel.index,
            open_panel.columns,
            open_panel,
            market_loader.storage,
        )
        delist_dates = delist_on(symbols, market_loader.storage)
        factor_panels: Dict[str, np.ndarray] = {}
        factor_info = {}
        eligible = mask_frame.to_numpy(dtype=bool)
        source_count = len(symbols)
        # Include warmup and all historical members. Keep prices on *every* date,
        # even after an index exit, so existing holdings can be marked and sold.
        if compact:
            keep = eligible.any(axis=0)
            if keep.any() and not keep.all():
                open_panel = open_panel.loc[:, keep]
                symbols = list(open_panel.columns.astype(str))
                eligible = np.ascontiguousarray(eligible[:, keep])
                market = {key: np.ascontiguousarray(value[:, keep]) for key, value in market.items()}
                delist_dates = np.asarray(delist_dates)[keep]
        first = int(open_panel.index.searchsorted(start)) if start else 0
        sizes = eligible[first:].sum(axis=1)
        names = [str(n) for n in (factors or ()) if n]
        if names:
            log.info("加载因子 %s", names)
            loader = factor_loader or FactorPanelLoader()
            subset = {"symbols": symbols} if len(symbols) < source_count else {}
            loaded = loader.load_many(names, start_date=dates[0], end_date=dates[-1], **subset)
            for name in names:
                panel = loaded.get(name)
                if panel is None or panel.empty:
                    raise ValueError(f"因子 {name} 没有数据")
                aligned = _align(panel, open_panel)
                values = aligned.to_numpy(copy=False)
                factor_panels[name] = values
                storage = getattr(loader, "storage", None)
                info = storage.factor_info(name) if hasattr(storage, "factor_info") else {}
                last = info.get("processed_through")
                counts = (np.isfinite(values[first:]) & eligible[first:]).sum(axis=1)
                if last and last < dates[-1]:
                    log.warning("因子 %s 仅处理至 %s，回测止于 %s", name, last, dates[-1])
                info.update(
                    freshness=("stale" if last < dates[-1] else "current") if last else "unknown",
                    empty_dates=[d for d, n, size in zip(dates[first:], counts, sizes)
                                 if not n and size],
                    coverage=float(counts.sum() / max(1, sizes.sum())),
                )
                factor_info[name] = info
        dividends = _load_stock_dividends(market_loader, dates, symbols, log)
        log.info("面板就绪")
        store = cls(
            dates=dates,
            symbols=symbols,
            market=market,
            mask=eligible,
            factors=factor_panels,
            active_start=start,
            delist_on=delist_dates,
            dividends=dividends,
        )
        store.source_info = {
            "market_generation": getattr(getattr(market_loader, "projection", None), "generation_id", None),
            "factors": factor_info, "source_stocks": source_count, "panel_stocks": len(symbols),
            "research_adjust": "hfq", "execution_adjust": "none",
        }
        if specific_benchmark:
            from .specific import attach_specific
            attach_specific(store, market_loader.storage, specific_benchmark)
        return store

    @classmethod
    def _load_etf(
        cls,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        market_fields: Sequence[str] = ("close", "vol", "amount"),
        warmup: int = 0,
        market_loader: Optional[MarketPanelLoader] = None,
    ) -> "PanelStore":
        """场内基金面板：etf_data 成交价，上市/退市 mask，不走 A 股 Universes。"""
        market_loader = market_loader or MarketPanelLoader()
        log = logging.getLogger("StrategyEngine")
        fetch_start = _warmup_start(market_loader, start, warmup)
        if warmup and fetch_start != start:
            log.info("预热 %s 个交易日，加载 ETF %s ~ %s，回测从 %s 起", warmup, fetch_start or "库起点", end or "库终点", start)
        else:
            log.info("加载 ETF open %s ~ %s", start or "库起点", end or "库终点")
        open_panel = market_loader.load_etf_open(start_date=fetch_start, end_date=end)
        if open_panel.empty:
            raise ValueError("ETF open 面板为空")
        open_panel = open_panel.copy(deep=False)
        open_panel.index = pd.to_datetime(open_panel.index).strftime("%Y-%m-%d")
        if fetch_start:
            open_panel = open_panel.loc[open_panel.index >= fetch_start]
        if end:
            open_panel = open_panel.loc[open_panel.index <= end]
        if open_panel.empty:
            raise ValueError("指定区间内没有 ETF 交易日")
        if start and not (open_panel.index >= start).any():
            raise ValueError(f"预热后仍没有 {start} 及之后的交易日")
        dates = [str(d) for d in open_panel.index]
        symbols = [str(c) for c in open_panel.columns]
        log.info("交易日 %s 天 × ETF %s 只", len(dates), len(symbols))
        market: Dict[str, np.ndarray] = {
            "open": open_panel.to_numpy(dtype=np.float64),
        }
        for field in market_fields:
            name = str(field)
            if name == "open":
                continue
            log.info("加载 ETF %s", name)
            try:
                panel = market_loader.load_etf_field(name, start_date=fetch_start, end_date=end)
            except ValueError:
                log.warning("ETF 字段 %s 不在库中，跳过", name)
                continue
            if panel is None or panel.empty:
                log.warning("ETF 字段 %s 为空，跳过", name)
                continue
            aligned = _align(panel, open_panel)
            market[name] = aligned.to_numpy(dtype=np.float64)
        mask = _etf_listing_mask(dates, symbols, market_loader.storage, market["open"])
        delist_dates = _etf_delist_on(symbols, market_loader.storage)
        close_arr = market.get("close")
        if close_arr is None:
            try:
                close_panel = market_loader.load_etf_field(
                    "close", start_date=fetch_start, end_date=end
                )
            except ValueError:
                close_panel = None
            if close_panel is not None and not close_panel.empty:
                aligned = close_panel.copy()
                aligned.index = pd.to_datetime(aligned.index).strftime("%Y-%m-%d")
                aligned = aligned.reindex(index=open_panel.index, columns=open_panel.columns)
                close_arr = aligned.to_numpy(dtype=np.float64)
                market["close"] = close_arr
        pre_arr = None
        try:
            pre_panel = market_loader.load_etf_field(
                "pre_close", start_date=fetch_start, end_date=end
            )
        except ValueError:
            pre_panel = None
        if pre_panel is not None and not pre_panel.empty:
            aligned = pre_panel.copy()
            aligned.index = pd.to_datetime(aligned.index).strftime("%Y-%m-%d")
            aligned = aligned.reindex(index=open_panel.index, columns=open_panel.columns)
            pre_arr = aligned.to_numpy(dtype=np.float64)
        splits = {}
        if close_arr is not None and pre_arr is not None:
            # A split changes units on its effective date. Never rewrite past execution prices.
            steps = _etf_share_steps(close_arr, pre_arr)
            market["adj_factor"] = np.cumprod(steps, axis=0)
            for i in np.flatnonzero((steps != 1).any(axis=1)):
                idx = np.flatnonzero(steps[i] != 1)
                splits[dates[i]] = (idx, steps[i, idx])
            log.info("ETF 份额折算 %s 日，原价撮合，研究窗口后复权", len(splits))
        store = cls(
            dates=dates,
            symbols=symbols,
            market=market,
            mask=mask,
            factors={},
            active_start=start,
            delist_on=delist_dates,
        )
        store.splits = splits
        store.source_info = {"execution_adjust": "none", "research_adjust": "hfq" if "adj_factor" in market else "none",
                             "split_source": "pre_close", "split_days": len(splits)}
        return store

    def date_index(self, date: str) -> int:
        try:
            return self._index[str(date)]
        except KeyError as exc:
            raise KeyError(f"未知交易日 {date}") from exc

    def panel_for(self, field: str) -> np.ndarray:
        key = str(field)
        if key in self.market:
            return self.market[key]
        if key in self.factors:
            return self.factors[key]
        raise KeyError(self._missing_message(key))

    def market_row(self, field: str, t: int) -> np.ndarray:
        key = str(field)
        panel = self.market.get(key)
        if panel is None:
            raise KeyError(self._missing_message(key, kind="行情"))
        return panel[t].copy()

    def factor_row(self, name: str, t: int) -> np.ndarray:
        key = str(name)
        panel = self.factors.get(key)
        if panel is None:
            raise KeyError(self._missing_message(key, kind="因子"))
        return panel[t].copy()

    def day_context(
        self,
        t: int,
        *,
        position: np.ndarray,
        cash: float,
        value: float,
        execute_on: Optional[str],
    ) -> DayContext:
        return DayContext(
            store=self,
            t=t,
            asof=self.dates[t],
            execute_on=execute_on,
            position=position,
            cash=cash,
            value=value,
        )

    def _missing_message(self, name: str, kind: str = "字段") -> str:
        market = sorted(self.market)
        factors = sorted(self.factors)
        return (
            f"本次回测未装载{kind} {name!r}。"
            f"已装行情 {market or '无'}，因子 {factors or '无'}"
        )


_ETF_QFQ_MIN_STEP = 0.15


def _etf_share_steps(close, pre_close, min_step=_ETF_QFQ_MIN_STEP):
    """根据当日 pre_close 和前日 close 推断折算，兼容合并份额。"""
    close = np.asarray(close, dtype=np.float64)
    pre_close = np.asarray(pre_close, dtype=np.float64)
    if close.shape != pre_close.shape:
        raise ValueError("ETF close 和 pre_close 形状不一致")
    steps = np.ones_like(close)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = pre_close[1:] / close[:-1]
    valid = (close[:-1] > 0) & (pre_close[1:] > 0) & (ratio > .05) & (ratio < 20)
    jumped = valid & (np.abs(np.log(np.clip(ratio, 1e-12, 1e12))) >= np.log1p(min_step))
    np.divide(1., ratio, out=steps[1:], where=jumped)
    return steps


def etf_qfq_factor(close: np.ndarray, pre_close: np.ndarray, *,
                   min_step: float = _ETF_QFQ_MIN_STEP) -> np.ndarray:
    """兼容研究工具的前复权系数，不参与回测。"""
    adj = np.cumprod(_etf_share_steps(close, pre_close, min_step), axis=0)
    return adj / adj[-1:] if len(adj) else adj


def _load_stock_dividends(market_loader, dates: Sequence[str], symbols: Sequence[str], log) -> DividendBook:
    storage = getattr(market_loader, "storage", None)
    if storage is None:
        return {}
    book = load_dividend_schedule(storage, dates, symbols)
    events = sum(int(item[0].size) for item in book.values())
    if events:
        log.info("分红实施 %s 笔，除权日 %s 天", events, len(book))
    else:
        log.info("分红表在本区间没有可入账的实施记录")
    return book


def _warmup_start(market_loader: MarketPanelLoader, start: Optional[str], warmup: int) -> Optional[str]:
    """在 start 之前再取 warmup 个交易日，供 ctx.history 使用。"""
    if not start or int(warmup) <= 0:
        return start
    calendar = market_loader.storage.list_trade_dates(end_date=start)
    if len(calendar) <= int(warmup):
        return calendar[0] if calendar else start
    return calendar[-int(warmup)]


def _etf_delist_on(symbols: Sequence[str], storage) -> np.ndarray:
    n = len(symbols)
    out = np.full(n, "", dtype="U10")
    try:
        basic = storage.read_etf_basic()
    except Exception:
        return out
    if basic is None or basic.empty or "delist_date" not in basic.columns:
        return out
    series = (
        basic.drop_duplicates("symbol").set_index("symbol")["delist_date"].map(iso_day)
    )
    mapped = series.reindex([str(s) for s in symbols])
    text = mapped.fillna("").astype(str).to_numpy()
    out[:] = np.where(np.asarray([len(x) == 10 for x in text]), text, "")
    return out


def _etf_listing_mask(
    dates: Sequence[str],
    symbols: Sequence[str],
    storage,
    open_panel: np.ndarray,
) -> np.ndarray:
    """已上市、未到退市日、且当日有开盘。"""
    mask = np.isfinite(np.asarray(open_panel, dtype=np.float64))
    try:
        basic = storage.read_etf_basic()
    except Exception:
        return mask
    if basic is None or basic.empty:
        return mask
    work = basic.drop_duplicates("symbol").set_index("symbol")
    list_dates = work["list_date"].map(iso_day) if "list_date" in work.columns else None
    delist_dates = work["delist_date"].map(iso_day) if "delist_date" in work.columns else None
    day_arr = np.asarray([str(d) for d in dates], dtype="U10")
    for j, symbol in enumerate(symbols):
        listed = ""
        delisted = ""
        if list_dates is not None and symbol in list_dates.index:
            listed = str(list_dates.loc[symbol] or "")
            if listed == "nan":
                listed = ""
        if delist_dates is not None and symbol in delist_dates.index:
            delisted = str(delist_dates.loc[symbol] or "")
            if delisted == "nan":
                delisted = ""
        if len(listed) == 10:
            mask[:, j] &= day_arr >= listed
        if len(delisted) == 10:
            mask[:, j] &= day_arr < delisted
    return mask
