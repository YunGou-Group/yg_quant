#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""会计与价量两条计算路径。报表面板按行情对象缓存，日频宽表不缓存。"""

from __future__ import annotations

import weakref
from typing import Dict, Optional

import numpy as np
import pandas as pd

from DailyUpdates.factor_updates.base_factor import BaseFactor
from DailyUpdates.factor_updates.cache import register_cleanup
from DailyUpdates.factor_updates.day_runtime import roll
from DailyUpdates.factor_updates.factors._shared_panel import (
    stock_frame,
    to_wide,
    wide_to_long,
)

from ._acct import events_for, signal_frame
from ._common import YUAN_PER_WAN, empty_wide, pit_events, safe_div
from ._io import load_industry, load_list_dates, load_statements
from ._px import (
    book_to_market,
    coskewness,
    daily_styles,
    earnings_to_price,
    firm_age,
    high_52,
    industry_momentum,
    intangible,
    market_return,
    monthly_last,
    monthly_return,
    on_calendar,
    payout_yield,
    price_delay,
    residual_momentum,
    return_skew_3f,
    sales_to_price,
    trailing_return,
    trend_factor,
)
from ._statements import prepare_panel

_ACCT: Dict[tuple, tuple] = {}
_PX: Dict[int, tuple] = {}

@register_cleanup
def clear_engine_cache() -> None:
    _ACCT.clear()
    _PX.clear()


_DIRECT = {
    "accruals",
    "abnormal_accruals",
    "pct_acc",
    "pct_tot_acc",
    "total_accruals",
    "noa",
    "dnoa",
    "ch_nwc",
    "ch_nncoa",
    "del_coa",
    "del_col",
    "gr_ltnoa",
    "ch_inv",
    "invest_ppe_inv",
    "del_lti",
    "cash",
    "tang",
    "del_equ",
    "del_finl",
    "del_net_fin",
    "net_debt_finance",
    "net_equity_finance",
    "xfin",
    "debt_issuance",
    "composite_debt_issuance",
    "gp",
    "oper_prof",
    "cb_oper_prof",
    "op_leverage",
    "ch_asset_turnover",
    "gr_sale_to_gr_inv",
    "gr_sale_to_gr_overhead",
    "mean_rank_rev_growth",
    "tax",
    "ch_tax",
    "earnings_surprise",
    "revenue_surprise",
    "num_earn_increase",
    "earnings_consistency",
    "ps",
    "oscore",
    "herf",
}


def extract_acct(
    data: pd.DataFrame,
    key: str,
    start_date: Optional[str] = None,
    statements: Optional[dict] = None,
    industry: Optional[pd.DataFrame] = None,
    *, as_panel: bool = False,
) -> pd.DataFrame:
    frame = stock_frame(data)
    template = _calendar(frame)
    if template is None:
        return pd.DataFrame() if as_panel else _empty_long()
    signals = _signals(data, statements, industry)
    wide = _acct_wide(signals, frame, template, key)
    return wide if as_panel else wide_to_long(wide, start_date)


def extract_price(
    data: pd.DataFrame,
    key: str,
    start_date: Optional[str] = None,
    industry: Optional[pd.DataFrame] = None,
    list_dates: Optional[pd.Series] = None,
    *, as_panel: bool = False,
) -> pd.DataFrame:
    frame = stock_frame(data)
    template = _calendar(frame)
    if template is None:
        return pd.DataFrame() if as_panel else _empty_long()
    if key == "ind_mom" and industry is None:
        industry = load_industry()
    if key == "firm_age" and list_dates is None:
        list_dates = load_list_dates()
    bundle = _price_bundle(data, frame)
    wide = _price_wide(bundle, template, key, industry, list_dates)
    return wide if as_panel else wide_to_long(wide, start_date)


def _calendar(frame: pd.DataFrame) -> Optional[pd.DataFrame]:
    for field in ("close", "total_mv", "pct_chg"):
        if field in frame.columns:
            return to_wide(frame, field)
    return None


def _signals(
    data: pd.DataFrame,
    statements: Optional[dict],
    industry: Optional[pd.DataFrame],
) -> pd.DataFrame:
    token = id(statements) if statements is not None else None
    key = (id(data), token, id(industry))
    hit = _ACCT.get(key)
    if hit is not None and hit[0]() is data and hit[2] is statements and hit[3] is industry:
        return hit[1]
    raw = statements if statements is not None else load_statements()
    members = industry if industry is not None else load_industry()
    panel = prepare_panel(raw or {})
    signals = signal_frame(panel, members)
    _ACCT.clear()
    _ACCT[key] = (weakref.ref(data), signals, statements, industry)
    return signals


def _acct_wide(
    signals: pd.DataFrame,
    frame: pd.DataFrame,
    template: pd.DataFrame,
    key: str,
) -> pd.DataFrame:
    if signals is None or signals.empty:
        return empty_wide(template.index, template.columns)
    if key in _DIRECT:
        return _pit(signals, key, template)
    if key == "announcement_return":
        return _announcement(signals, frame, template)
    if key == "am":
        return _assets_to_market(signals, frame, template)
    if key == "net_debt_price":
        return _net_debt_price(signals, frame, template)
    if key in {"ebm", "bpebm"}:
        ebm, spread = _equity_book(signals, frame, template)
        return ebm if key == "ebm" else spread
    if key == "equity_duration":
        return _duration(signals, frame, template)
    if key == "accruals_bm":
        return _accruals_bm(signals, frame, template)
    if key == "ms":
        return _ms(signals, frame, template)
    return empty_wide(template.index, template.columns)


def _pit(signals: pd.DataFrame, key: str, template: pd.DataFrame) -> pd.DataFrame:
    return pit_events(events_for(signals, key), template.index, template.columns)


def _piece(signals: pd.DataFrame, key: str, template: pd.DataFrame) -> pd.DataFrame:
    return _pit(signals, key, template)


def _mv(frame: pd.DataFrame, template: pd.DataFrame) -> Optional[pd.DataFrame]:
    if "total_mv" not in frame.columns:
        return None
    return to_wide(frame, "total_mv").reindex(
        index=template.index, columns=template.columns
    )


def _assets_to_market(signals, frame, template) -> pd.DataFrame:
    mv = _mv(frame, template)
    if mv is None:
        return empty_wide(template.index, template.columns)
    assets = _piece(signals, "at_piece", template)
    return safe_div(assets / YUAN_PER_WAN, mv.where(mv > 0))


def _net_debt_price(signals, frame, template) -> pd.DataFrame:
    mv = _mv(frame, template)
    if mv is None:
        return empty_wide(template.index, template.columns)
    debt = _piece(signals, "debt_piece", template)
    cash = _piece(signals, "cash_piece", template)
    return safe_div((debt - cash) / YUAN_PER_WAN, mv.where(mv > 0))


def _equity_book(signals, frame, template):
    empty = empty_wide(template.index, template.columns)
    mv = _mv(frame, template)
    if mv is None:
        return empty, empty
    equity = _piece(signals, "eq_piece", template)
    cash = _piece(signals, "cash_piece", template).fillna(0.0)
    debt = _piece(signals, "debt_piece", template).fillna(0.0)
    cash = cash.where(equity.notna())
    debt = debt.where(equity.notna())
    me = mv * YUAN_PER_WAN
    ebm = safe_div(equity + cash - debt, me + cash - debt)
    book = safe_div(equity, me.where(me > 0))
    return ebm, book - ebm


def _duration(signals, frame, template) -> pd.DataFrame:
    mv = _mv(frame, template)
    if mv is None:
        return empty_wide(template.index, template.columns)
    me = (mv * YUAN_PER_WAN).where(mv > 0)
    md = _piece(signals, "duration_md", template)
    pv = _piece(signals, "duration_pv", template)
    tail = 10.0 + 1.12 / 0.12
    return safe_div(md, me) + tail * (1.0 - safe_div(pv, me))


def _book_to_market_daily(signals, frame, template) -> Optional[pd.DataFrame]:
    mv = _mv(frame, template)
    if mv is None:
        return None
    equity = _piece(signals, "eq_piece", template)
    return safe_div(equity / YUAN_PER_WAN, mv.where(mv > 0))


def _ms(signals, frame, template) -> pd.DataFrame:
    score = _pit(signals, "ms_score", template)
    book = _book_to_market_daily(signals, frame, template)
    if book is None:
        return score
    low = book.rank(axis=1, pct=True) <= 0.5
    return score.where(low)


def _accruals_bm(signals, frame, template) -> pd.DataFrame:
    accruals = _pit(signals, "accruals", template)
    book = _book_to_market_daily(signals, frame, template)
    out = empty_wide(template.index, template.columns)
    if book is None:
        return out
    acc_rank = accruals.rank(axis=1, pct=True)
    book_rank = book.rank(axis=1, pct=True)
    long = (acc_rank >= 0.8) & (book_rank <= 0.2)
    short = (acc_rank <= 0.2) & (book_rank >= 0.8)
    out = out.mask(long, 1.0).mask(short, 0.0)
    return out


def _announcement(signals, frame, template) -> pd.DataFrame:
    if "pct_chg" not in frame.columns or "total_mv" not in frame.columns:
        return empty_wide(template.index, template.columns)
    ret = to_wide(frame, "pct_chg") / 100.0
    mv = to_wide(frame, "total_mv")
    ret = ret.reindex(index=template.index, columns=template.columns)
    mv = mv.reindex(index=template.index, columns=template.columns)
    excess = ret.sub(market_return(ret, mv), axis=0)
    cumulative = excess.cumsum()
    calendar = pd.to_datetime(template.index)
    events = signals.loc[
        signals["ann_date"].notna() & signals["ts_code"].notna(),
        ["ts_code", "ann_date", "end_date"],
    ].copy()
    if events.empty:
        return empty_wide(template.index, template.columns)
    pos = calendar.searchsorted(pd.to_datetime(events["ann_date"]), side="left")
    end = pos + 2
    start = pos - 1
    columns = pd.Index(template.columns).get_indexer(events["ts_code"].astype(str))
    valid = (start >= 0) & (end < len(calendar)) & (columns >= 0)
    picked = events.loc[valid].copy()
    if picked.empty:
        return empty_wide(template.index, template.columns)
    values = cumulative.to_numpy(dtype=np.float64)
    end_i = end[valid]
    start_i = start[valid]
    col_i = columns[valid]
    before = np.where(start_i > 0, values[start_i - 1, col_i], 0.0)
    window = values[end_i, col_i] - before
    picked["value"] = window
    picked["ann_date"] = calendar[end_i]
    return pit_events(picked, template.index, template.columns)


class _Bundle:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame
        self.close = _field(frame, "close")
        self.high = _field(frame, "high")
        self.pct = _field(frame, "pct_chg")
        self.mv = _field(frame, "total_mv")
        self.pb = _field(frame, "pb")
        self.pe = _field(frame, "pe_ttm")
        self.ps = _field(frame, "ps_ttm")
        self.dv = _field(frame, "dv_ttm")
        self.shares = _field(frame, "total_share")
        self.monthly = monthly_return(self.pct) if self.pct is not None else None
        self._styles = None

    def styles(self) -> Optional[pd.DataFrame]:
        if self._styles is not None:
            return self._styles
        if self.pct is None or self.mv is None:
            return None
        ret = self.pct / 100.0
        book = (
            book_to_market(self.pb)
            if self.pb is not None
            else pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
        )
        self._styles = daily_styles(ret, self.mv, book)
        return self._styles

    def market(self) -> Optional[pd.Series]:
        styles = self.styles()
        if styles is None:
            return None
        return styles["mkt"]


def _field(frame: pd.DataFrame, name: str) -> Optional[pd.DataFrame]:
    if name not in frame.columns:
        return None
    return to_wide(frame, name)


def _price_bundle(data: pd.DataFrame, frame: pd.DataFrame) -> _Bundle:
    hit = _PX.get(id(data))
    if hit is not None and hit[0]() is data:
        return hit[1]
    bundle = _Bundle(frame)
    _PX.clear()
    _PX[id(data)] = (weakref.ref(data), bundle)
    return bundle


def _price_wide(bundle, template, key, industry, list_dates) -> pd.DataFrame:
    built = _PRICE_BUILD.get(key)
    if built is None:
        return empty_wide(template.index, template.columns)
    wide = built(bundle, industry, list_dates)
    if wide is None:
        return empty_wide(template.index, template.columns)
    return _align(on_calendar(wide, template.index), template)


def _align(wide: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    out = wide.copy()
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out = out[~out.index.duplicated(keep="last")]
    return out.reindex(index=template.index, columns=template.columns)


def _need_monthly(bundle: _Bundle) -> Optional[pd.DataFrame]:
    return bundle.monthly


def _mom(bundle, start: int, end: int, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if monthly is None:
        return None
    return trailing_return(monthly, start, end)


def _comp_equ(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if monthly is None or bundle.mv is None:
        return None
    level = monthly_last(bundle.mv).reindex(monthly.index)
    growth = np.log(level.where(level > 0)) - np.log(level.where(level > 0).shift(60))
    held = np.log1p(monthly).rolling(60, min_periods=60).sum()
    return growth - held


def _share_iss(bundle, months: int, industry=None, list_dates=None):
    if bundle.shares is None:
        return None
    level = monthly_last(bundle.shares)
    lagged = level.shift(months)
    return (level / lagged - 1.0).where(lagged > 0)


def _share_1y(bundle, industry=None, list_dates=None):
    if bundle.shares is None:
        return None
    level = monthly_last(bundle.shares)
    base = level.shift(18)
    recent = level.shift(6)
    return (recent / base - 1.0).where(base > 0)


def _payout(bundle, industry=None, list_dates=None):
    if bundle.dv is None:
        return None
    return payout_yield(bundle.dv)


def _intan(bundle, ratio: Optional[pd.DataFrame]):
    monthly = _need_monthly(bundle)
    if monthly is None or ratio is None:
        return None
    return intangible(monthly, ratio)


def _season_short(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if monthly is None:
        return None
    return monthly.shift(12)


def _season(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if monthly is None:
        return None
    parts = [monthly.shift(lag) for lag in (24, 36, 48, 60)]
    stacked = pd.concat(parts, axis=0, keys=range(4))
    count = stacked.groupby(level=1).count()
    mean = stacked.groupby(level=1).mean()
    return mean.where(count.eq(4))


def _residual(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    styles = bundle.styles()
    if monthly is None or styles is None:
        return None
    return residual_momentum(monthly, styles)


def _high(bundle, industry=None, list_dates=None):
    if bundle.close is None or bundle.high is None:
        return None
    return high_52(bundle.close, bundle.high)


def _ind_mom(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if monthly is None or bundle.mv is None or industry is None:
        return None
    return industry_momentum(monthly, bundle.mv, industry)


def _delay(bundle, industry=None, list_dates=None):
    styles = bundle.styles()
    if bundle.pct is None or styles is None:
        return None
    return price_delay(bundle.pct / 100.0, styles["mkt"])


def _skew(bundle, industry=None, list_dates=None):
    styles = bundle.styles()
    if bundle.pct is None or styles is None:
        return None
    return return_skew_3f(bundle.pct / 100.0, styles)


def _coskew(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    market = bundle.market()
    if monthly is None or market is None:
        return None
    from ._px import month_ends

    period = pd.to_datetime(market.index).to_period("M")
    last = np.expm1(np.log1p(market).groupby(period).sum())
    last.index = pd.to_datetime(month_ends(market.index).reindex(last.index).to_numpy())
    return coskewness(monthly, last.reindex(monthly.index))


def _trend(bundle, industry=None, list_dates=None):
    monthly = _need_monthly(bundle)
    if bundle.close is None or monthly is None:
        return None
    return trend_factor(bundle.close, monthly)


def _age(bundle, industry=None, list_dates=None):
    if bundle.close is None or list_dates is None or len(list_dates) == 0:
        return None
    return firm_age(bundle.close.index, bundle.close.columns, list_dates)


_PRICE_BUILD = {
    "comp_equ_iss": _comp_equ,
    "share_iss_1y": _share_1y,
    "share_iss_5y": lambda bundle, industry=None, list_dates=None: _share_iss(
        bundle, 60
    ),
    "payout_yield": _payout,
    "intan_bm": lambda bundle, industry=None, list_dates=None: _intan(
        bundle, book_to_market(bundle.pb) if bundle.pb is not None else None
    ),
    "intan_ep": lambda bundle, industry=None, list_dates=None: _intan(
        bundle, earnings_to_price(bundle.pe) if bundle.pe is not None else None
    ),
    "intan_sp": lambda bundle, industry=None, list_dates=None: _intan(
        bundle, sales_to_price(bundle.ps) if bundle.ps is not None else None
    ),
    "mom_12m": lambda bundle, industry=None, list_dates=None: _mom(bundle, 12, 1),
    "mom_6m": lambda bundle, industry=None, list_dates=None: _mom(bundle, 6, 1),
    "int_mom": lambda bundle, industry=None, list_dates=None: _mom(bundle, 12, 7),
    "residual_momentum": _residual,
    "lr_reversal": lambda bundle, industry=None, list_dates=None: _mom(bundle, 36, 13),
    "mr_reversal": lambda bundle, industry=None, list_dates=None: _mom(bundle, 18, 13),
    "high_52": _high,
    "ind_mom": _ind_mom,
    "mom_season_short": _season_short,
    "mom_season": _season,
    "price_delay_rsq": _delay,
    "return_skew_3f": _skew,
    "coskewness": _coskew,
    "trend_factor": _trend,
    "firm_age": _age,
}


def _empty_long() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "ts_code", "factor_value"])


def install(namespace: dict, module_name: str, specs, extract) -> None:
    """注册研究阶段因子。stage 固定为 candidate，避免被实盘选择器当成生产因子。"""
    for factor_name, key, desc, lookback, deps in specs:
        cls = _make(factor_name, key, desc, lookback, deps, extract)
        cls.__module__ = module_name
        namespace[cls.__name__] = cls


def _make(factor_name, key, desc, lookback, deps, extract):
    class _Factor(BaseFactor):
        name = factor_name
        description = desc
        dependencies = list(deps)
        role = "alpha"
        stage = "candidate"
        lookback_days = int(lookback)
        _key = key

        cache_group = "osap"

        def calculate_panel(self, data: pd.DataFrame) -> pd.DataFrame:
            return extract(data, self._key, as_panel=True)

        def calculate(self, data, start_date=None):
            return extract(data, self._key, start_date=start_date)

    safe = "".join(part.title() for part in factor_name.split("_"))
    _Factor.__name__ = f"{safe}Factor"
    _Factor.__qualname__ = _Factor.__name__
    return _Factor
