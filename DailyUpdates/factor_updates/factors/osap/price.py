#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只用行情字段就能算的 OSAP 价量因子。月频信号在月末形成，之后沿交易日填充。"""

from __future__ import annotations

from ._engine import extract_price, install


def _spec(key: str, desc: str, lookback: int, deps: tuple):
    return (f"osap_{key}", key, desc, lookback, deps)


_RET = ("close", "pct_chg")
_RET_MV = ("close", "pct_chg", "total_mv")
_RET_PB = ("close", "pct_chg", "total_mv", "pb")

_SPECS = [
    _spec(
        "comp_equ_iss",
        "五年市值对数增长减去同期持有收益，用来近似股权发行。",
        2200,
        _RET_MV,
    ),
    _spec("share_iss_1y", "6 个月前总股本相对 18 个月前的变化。", 800, ("close", "total_share")),
    _spec("share_iss_5y", "总股本相对 60 个月前的变化。", 2200, ("close", "total_share")),
    _spec("payout_yield", "股息率。直接使用 dv_ttm，不含回购。", 40, ("close", "dv_ttm")),
    _spec(
        "intan_bm",
        "过去 60 个月收益对五年前账面市值比及其变化的横截面残差。",
        2200,
        ("close", "pct_chg", "pb"),
    ),
    _spec(
        "intan_ep",
        "过去 60 个月收益对五年前盈利市值比及其变化的横截面残差。",
        2200,
        ("close", "pct_chg", "pe_ttm"),
    ),
    _spec(
        "intan_sp",
        "过去 60 个月收益对五年前销售市值比及其变化的横截面残差。",
        2200,
        ("close", "pct_chg", "ps_ttm"),
    ),
    _spec("mom_12m", "第 t-12 到 t-1 月的累计收益。", 450, _RET),
    _spec("mom_6m", "第 t-6 到 t-1 月的累计收益。", 400, _RET),
    _spec("int_mom", "第 t-12 到 t-7 月的累计收益。", 450, _RET),
    _spec(
        "residual_momentum",
        "用前 36 个月估计三因子残差，再取最近 11 个月残差的均值除以波动。",
        1600,
        _RET_PB,
    ),
    _spec("lr_reversal", "第 t-36 到 t-13 月的累计收益。", 2200, _RET),
    _spec("mr_reversal", "第 t-18 到 t-13 月的累计收益。", 800, _RET),
    _spec("high_52", "收盘价除以过去 252 个交易日最高价。", 400, ("close", "high")),
    _spec(
        "ind_mom",
        "行业过去第 t-6 到 t-1 月的市值加权收益。行业取二级，没有则取一级。",
        400,
        _RET_MV,
    ),
    _spec("mom_season_short", "12 个月前那一个月份的收益。", 500, _RET),
    _spec("mom_season", "24、36、48、60 个月前同月收益的平均。四个都要有。", 2200, _RET),
    _spec(
        "price_delay_rsq",
        "过去 252 个交易日里，市场收益及其 1 到 4 日滞后比仅用同期市场多出来的解释力。",
        400,
        _RET_MV,
    ),
    _spec(
        "return_skew_3f",
        "月内日收益对市场、规模和账面市值比回归后，残差的偏度。",
        80,
        _RET_PB,
    ),
    _spec(
        "coskewness",
        "过去 60 个月收益相对市值加权市场收益的协偏度。",
        2200,
        _RET_MV,
    ),
    _spec(
        "trend_factor",
        "3 到 200 日均线偏离对上月收益的横截面系数，用到本月信号上。",
        450,
        _RET,
    ),
    _spec("firm_age", "上市月数。交易日减上市日，再除以 30.4375。", 40, ("close",)),
]

install(globals(), __name__, _SPECS, extract_price)
