#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把本地 CNE5-lite 风格接到 run_attribution 的 stock.factor 输入。

逻辑对齐原业绩归因器 methodology §5：
  active_exposure = portfolio_exposure - benchmark_exposure
  factor_contribution = active_exposure × factor_return
十个风格名与 RiceQuant Barra v1 相同；原料是 bin 里的 style_* + 现算 NLSIZE，
行业哑变量与截距（市场联动）来自同一张 X_T。不是 RQData；缺 bin 直接失败。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from RiskModel.exposure import (
    INDUSTRY_PREFIX,
    NLSIZE_NAME,
    RAW_STYLE_NAMES,
    SIZE_NAME,
    ExposureEngine,
    ExposureMatrix,
    is_industry_col,
)
from DataStore import FactorPanelLoader, MarketPanelLoader
from RiskModel.industry import load_l1_code_panel
from RiskModel.attribution import decompose
from RiskModel.style_returns import StyleReturnEngine
from Universes.catalog import build_mask

from . import ledger

_LOG = logging.getLogger("StrategyEngine")

# RiceQuant model="v1" 的固定十风格，顺序与 rqdata_adapter 一致。
BARRA_V1_STYLE_FACTORS: Tuple[str, ...] = (
    "beta",
    "momentum",
    "size",
    "earnings_yield",
    "residual_volatility",
    "growth",
    "book_to_price",
    "leverage",
    "liquidity",
    "non_linear_size",
)

LOCAL_TO_BARRA: Dict[str, str] = {
    "style_beta": "beta",
    "style_momentum": "momentum",
    "style_size": "size",
    "style_ey": "earnings_yield",
    "style_resvol": "residual_volatility",
    "style_growth": "growth",
    "style_leverage": "leverage",
    "style_btop": "book_to_price",
    "style_liquidity": "liquidity",
    NLSIZE_NAME: "non_linear_size",
}

FACTOR_LABELS: Dict[str, str] = {
    "beta": "贝塔",
    "momentum": "动量",
    "size": "市值",
    "earnings_yield": "盈利收益",
    "residual_volatility": "残余波动",
    "growth": "成长",
    "leverage": "杠杆",
    "liquidity": "流动性",
    "book_to_price": "账面市值比",
    "non_linear_size": "非线性市值",
    "comovement": "市场联动",
    "Specific": "特异收益",
    "Residual": "账本与模型差异",
    "Uncovered": "未覆盖贡献",
}

GROUP_STYLE = "风格偏好"
GROUP_INDUSTRY = "行业偏好"
GROUP_MARKET = "市场联动"
GROUP_SPECIFIC = "特异收益"
GROUP_ORDER = (GROUP_STYLE, GROUP_INDUSTRY, GROUP_MARKET, GROUP_SPECIFIC, "未覆盖贡献", "账本与模型差异")

_INDUSTRY_PREFIX = "industry:"


def build_factor_payload(
    storage,
    dates: Sequence[str],
    start_positions: Mapping[str, Mapping[str, float]],
    close_map: Mapping[str, Mapping[str, float]],
    cash_by_date: Mapping[str, float],
    *,
    benchmark_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
    db_path: Optional[str] = None,
    model_close: Optional[pd.DataFrame] = None,
) -> Tuple[dict, str]:
    """组合/基准期初权重 × 期初 X，乘当日截面因子收益。"""
    days = [str(d) for d in dates if str(d)]
    if len(days) < 2:
        raise ValueError("交易日不足，无法做风格因子归因。")
    try:
        payload = _build(
            storage,
            days,
            start_positions,
            close_map,
            cash_by_date,
            benchmark_weights=benchmark_weights,
            db_path=db_path,
            model_close=model_close,
        )
    except FileNotFoundError as exc:
        raise ValueError("风格 Bin 未就绪，无法做风格因子归因。") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"风格因子面板组装失败: {exc}") from exc
    if not payload:
        raise ValueError("风格暴露或因子收益为空，无法做风格因子归因。")
    diagnostics = payload["coverage"]
    incomplete = sum(day["portfolio_coverage"] < 1 - 1e-8 or day["benchmark_coverage"] < 1 - 1e-8
                     for day in diagnostics)
    missing = sum(day["benchmark_missing"] for day in diagnostics)
    return payload, (
        "风格因子用本地 CNE5-lite（style_* + 现算 NLSIZE + 申万一级），"
        "对应 Barra v1 十风格名；不是 RQData。因子收益是全市场截面 WLS；"
        f"覆盖不足 {incomplete} 期，缺少期初基准权重 {missing} 期。"
        "缺少暴露但有收益时单列未覆盖贡献。缺价和账本口径差异留在账本与模型差异中。"
    )


def summarize_factor_rows(rows: Sequence[Any]) -> List[Dict[str, Any]]:
    """把引擎逐日因子行收成一张表：贡献加总，暴露取日均。"""
    buckets: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        key = str(row.get("factor") or "").strip()
        if not key:
            continue
        item = buckets.setdefault(
            key,
            {
                "key": canonical_key(key),
                "name": display_name(key),
                "group": group_of(key),
                "portfolio_exposure": 0.0,
                "benchmark_exposure": 0.0,
                "active_exposure": 0.0,
                "factor_return": 0.0,
                "contribution": 0.0,
            },
        )
        contrib = _float(row.get("contribution"))
        item["contribution"] += contrib
        item["portfolio_exposure"] += _float(row.get("portfolio_exposure"))
        item["benchmark_exposure"] += _float(row.get("benchmark_exposure"))
        item["active_exposure"] += _float(row.get("active_exposure"))
        item["factor_return"] += _float(row.get("factor_return"))
        counts[key] = counts.get(key, 0) + 1
    out: List[Dict[str, Any]] = []
    for key, item in buckets.items():
        n = max(int(counts.get(key, 1)), 1)
        item["portfolio_exposure"] /= n
        item["benchmark_exposure"] /= n
        item["active_exposure"] /= n
        item["factor_return"] /= n
        out.append(item)
    return _sort_factor_rows(out)


def factor_group_totals(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    totals = {name: 0.0 for name in GROUP_ORDER[:4]}
    for row in rows:
        group = str(row.get("group") or "")
        if group in GROUP_ORDER:
            totals[group] = totals.get(group, 0.) + _float(row.get("contribution"))
    return [{"group": name, "contribution": totals[name]} for name in GROUP_ORDER if name in totals]


def group_of(factor: str) -> str:
    key = canonical_key(factor)
    if key in BARRA_V1_STYLE_FACTORS:
        return GROUP_STYLE
    if key == "comovement":
        return GROUP_MARKET
    if key in ("Uncovered", "Residual"):
        return FACTOR_LABELS[key]
    if key == "Specific":
        return GROUP_SPECIFIC
    if key.startswith(_INDUSTRY_PREFIX) or is_industry_col(factor) or factor.startswith(_INDUSTRY_PREFIX):
        return GROUP_INDUSTRY
    component = str(factor)
    if component.lower() in {"specific", "residual"}:
        return GROUP_SPECIFIC
    return GROUP_STYLE


def canonical_key(factor: str) -> str:
    text = str(factor or "").strip()
    if text in LOCAL_TO_BARRA:
        return LOCAL_TO_BARRA[text]
    if text in {"intercept", "Intercept"}:
        return "comovement"
    if text.lower() == "specific":
        return "Specific"
    if text.lower() == "residual":
        return "Residual"
    return text


def display_name(factor: str) -> str:
    key = canonical_key(factor)
    if key in FACTOR_LABELS:
        return FACTOR_LABELS[key]
    if key.startswith(_INDUSTRY_PREFIX):
        return key[len(_INDUSTRY_PREFIX) :]
    return key


def _build(
    storage,
    dates: Sequence[str],
    start_positions: Mapping[str, Mapping[str, float]],
    close_map: Mapping[str, Mapping[str, float]],
    cash_by_date: Mapping[str, float],
    *,
    benchmark_weights: Optional[Mapping[str, Mapping[str, float]]],
    db_path: Optional[str],
    model_close: Optional[pd.DataFrame] = None,
) -> Optional[dict]:
    start, end = dates[0], dates[-1]
    loader = FactorPanelLoader()
    raw = loader.load_many(RAW_STYLE_NAMES, start_date=start, end_date=end)
    if SIZE_NAME not in raw or raw[SIZE_NAME] is None or raw[SIZE_NAME].empty:
        return None
    close = model_close
    if close is None:
        close = MarketPanelLoader(db_path).load_field("close", start_date=start, end_date=end, adjust="hfq")
    if close is None or close.empty:
        return None
    close = _normalize_panel(close)
    raw_styles = {
        name: _normalize_panel(panel).reindex(index=close.index, columns=close.columns)
        for name, panel in raw.items()
        if panel is not None and not panel.empty
    }
    if SIZE_NAME not in raw_styles:
        return None
    mask = close.notna()
    try:
        universe = build_mask("all", close.index, close.columns, close, storage)
        if universe is not None and not universe.empty:
            aligned = universe.copy()
            aligned.index = pd.to_datetime(aligned.index).strftime("%Y-%m-%d")
            aligned.columns = [str(c) for c in aligned.columns]
            mask = mask & aligned.reindex(index=close.index, columns=close.columns).fillna(False)
    except Exception:
        _LOG.warning("因子归因股票池 mask 失败，改用有收盘价的股票", exc_info=True)

    codes = None
    labels: Dict[str, str] = {}
    try:
        codes, labels = load_l1_code_panel(storage, close.index, close.columns)
    except Exception:
        _LOG.warning("因子归因加载行业失败，风格仍继续", exc_info=True)
        codes = None

    exposures = ExposureEngine().build(
        raw_styles,
        mask,
        industry_codes=codes,
        industry_labels=labels,
        compact=True,
    )
    del raw, raw_styles, codes
    # T-1 的暴露和市值只配对 T-1 到 T 的收益。停牌缺价不向前填充。
    aligned = exposures.align(pd.Index(dates), close.columns)
    prices = close.reindex(index=list(dates)).to_numpy(dtype=float)
    portfolio = ledger.beginning_weights(dates, start_positions, close_map, cash_by_date)
    return _attribute_positions(aligned, dates, prices, close.columns, portfolio, benchmark_weights)


def _attribute_positions(model, dates, prices, symbols, portfolio, benchmark):
    names = [_publish_name(k, model) for k in ("intercept", *model.names)]
    symbol_idx = {s: i for i, s in enumerate(symbols)}
    engine = StyleReturnEngine()
    cap = model.weights.to_numpy() if model.weights is not None else None
    payload = {key: [] for key in ("exposures", "factor_returns", "specific_returns",
                                    "uncovered_returns", "coverage")}
    for t, (design, day) in enumerate(zip(model.designs(), dates[1:])):
        prev = dates[t]
        r = np.divide(prices[t + 1], prices[t], out=np.full(len(symbols), np.nan),
                      where=prices[t] > 0) - 1
        fit = engine.fit_day(design, r, None if cap is None else cap[t])
        port = portfolio.get(day, {})
        bench = (benchmark or {}).get(prev, {})
        missing = benchmark is not None and not bench
        weights = np.zeros((len(symbols), 2))
        for j, side in enumerate((port, bench)):
            for sym, value in side.items():
                if sym in symbol_idx:
                    weights[symbol_idx[sym], j] = value
        covered = design.valid_rows() & np.isfinite(r) & fit.valid
        gross = np.array([sum(map(abs, side.values())) for side in (port, bench)])
        ratio = np.divide(np.abs(weights[covered]).sum(0), gross,
                          out=np.ones(2), where=gross > 0)
        payload["coverage"].append({
            "period": day, "portfolio_coverage": float(ratio[0]),
            "benchmark_coverage": 0. if missing else float(ratio[1]),
            "benchmark_missing": missing, "model_count": fit.count,
            "model_rank": fit.rank, "model_columns": fit.columns,
        })
        if missing:
            # No valid active portfolio for this period. Reconcile via the ledger.
            continue
        uncovered = ~covered & np.isfinite(r)
        diff = weights[:, 0] - weights[:, 1]
        payload["uncovered_returns"].append({
            "period": day, "contribution": float(diff[uncovered] @ r[uncovered]),
        })
        if not fit.valid or not covered.any():
            continue
        parts = decompose(design.take(covered), r[covered], weights[covered], fit.coefficients)
        for k, name in enumerate(names):
            port_exp, bench_exp = parts.exposure[k]
            payload["exposures"].append({
                "period": day, "factor": name, "portfolio_exposure": float(port_exp),
                "benchmark_exposure": float(bench_exp), "active_exposure": float(port_exp - bench_exp),
            })
            payload["factor_returns"].append({
                "period": day, "factor": name, "factor_return": float(fit.coefficients[k]),
            })
        payload["specific_returns"].append({
            "period": day, "specific_contribution": float(parts.specific[0] - parts.specific[1]),
        })
    return payload


def _normalize_panel(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy(deep=False)
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out.columns = [str(c) for c in out.columns]
    return out


def _publish_name(name: str, exposures: ExposureMatrix) -> str:
    if name == "intercept":
        return "comovement"
    if name in LOCAL_TO_BARRA:
        return LOCAL_TO_BARRA[name]
    if is_industry_col(name):
        code = name[len(INDUSTRY_PREFIX) :] if name.startswith(INDUSTRY_PREFIX) else name
        label = (
            exposures.industry_labels.get(name)
            or exposures.industry_labels.get(code)
            or code
        )
        return f"{_INDUSTRY_PREFIX}{label}"
    return name


def _sort_factor_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rank = {name: i for i, name in enumerate(BARRA_V1_STYLE_FACTORS)}
    group_rank = {name: i for i, name in enumerate(GROUP_ORDER)}

    def key(row: Mapping[str, Any]):
        group = str(row.get("group") or "")
        ident = str(row.get("key") or "")
        if group == GROUP_STYLE:
            return (group_rank.get(group, 9), rank.get(ident, 99), ident)
        if ident == "comovement":
            return (group_rank.get(GROUP_MARKET, 9), 0, ident)
        if ident == "Specific":
            return (group_rank.get(GROUP_SPECIFIC, 9), 0, ident)
        if ident == "Residual":
            return (group_rank.get(GROUP_SPECIFIC, 9), 1, ident)
        return (group_rank.get(group, 9), 0, str(row.get("name") or ident))

    return [dict(row) for row in sorted(rows, key=key)]


def _float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number:
        return 0.0
    return number
