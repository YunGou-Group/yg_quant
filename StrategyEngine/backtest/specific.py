"""Market-wide risk data and realized active contributions on the execution ledger."""
import numpy as np
import pandas as pd

from RiskModel.industry import load_l1_code_panel
from RiskModel.specific import RAW_STYLE_NAMES, STYLES, realized_panels
from Universes.catalog import build_mask
from ..benchmark import constituent_weights


def attach_specific(panel, storage, benchmark):
    dates, symbols = pd.Index(panel.dates), pd.Index(panel.symbols)
    market = panel.market
    scale = np.where(market["adj_factor"] > 0, market["adj_factor"], np.nan)
    closes = pd.DataFrame(market["close"] * scale, index=dates, columns=symbols)
    mask = build_mask("all", dates, symbols, closes, storage)
    mask = closes.notna() & mask.reindex_like(closes).fillna(False)
    codes, _ = load_l1_code_panel(storage, dates, symbols)
    raw = {k: pd.DataFrame(panel.factors[k], index=dates, columns=symbols) for k in RAW_STYLE_NAMES}
    history = constituent_weights(storage, panel.dates, benchmark)
    if not history:
        raise ValueError(f"缺少 {benchmark} 历史权重，无法计算主动特异收益")
    bench = np.zeros(panel.mask.shape)
    previous = None
    for i, date in enumerate(dates):
        current = history.get(date)
        if not current:
            continue
        if current is previous:
            bench[i] = bench[i-1]
        else:
            bench[i] = pd.Series(current).reindex(symbols, fill_value=0).to_numpy()
        previous = current
    if not (bench[panel.active_index:].sum(axis=1) > 0).any():
        raise ValueError(f"{benchmark} 没有可用的同轴成分")
    market.update(realized_panels(raw, mask, codes, market["open"] * scale, closes.to_numpy()))
    market["risk_benchmark"] = bench
    panel.source_info.update(specific_benchmark=benchmark, specific_model="daily_active_v1")


def contribution(market, t, position, nav, report, exit_fee):
    """Carry yesterday's shares through close, adjust for actual signed open fills."""
    bench = market["risk_benchmark"][t-1]
    cc = market["specific_cc"][t]
    ok = np.isfinite(cc)
    holding = float((position[ok] - bench[ok]) @ cc[ok])
    portfolio_cov = 1. - position[~ok].sum()
    bench_cov = bench[ok].sum()
    trade = slip = 0.
    trade_cov = 1.
    fees = exit_fee
    if report is not None:
        filled = report.filled
        use = filled != 0
        opening = market["open"][t, use]
        intraday = market["specific_day"][t, use]
        delta = filled[use] * opening / nav
        slip = float(filled[use] @ (report.price[use] - opening)) / nav
        fees += report.fee
        valid = np.isfinite(intraday)
        trade = float(delta[valid] @ intraday[valid])
        if use.any():
            trade_cov = np.abs(delta[valid]).sum() / np.abs(delta).sum()
    gross = holding + trade if bench_cov > 0 and ok.any() else np.nan
    # Track actual beginning-of-period exposures, including fill failures and drift.
    # This is the same covered universe as the closing return decomposition.
    used = ok & ((position != 0) | (bench != 0))
    exposure = {}
    if np.isfinite(gross) and "risk_industry" in market:
        idx = np.flatnonzero(used)
        diff = position[idx] - bench[idx]
        for style in STYLES:
            exposure["active_" + style] = diff @ market["risk_"+style][t-1, idx]
        ids = market["risk_industry"][t-1, idx].astype(int)
        exposure["max_industry_deviation"] = np.abs(np.bincount(ids, weights=diff)).max()
    cost = fees / nav + slip
    return dict(specific_holding=holding if np.isfinite(gross) else np.nan,
                specific_trade=trade, specific_gross=gross, specific_cost=cost,
                specific_fees=fees/nav, specific_slippage=slip, net_specific=(gross if np.isfinite(gross) else 0.)-cost,
                specific_coverage=min(portfolio_cov, bench_cov, trade_cov, 1.), **exposure)


def summarize_specific(frame):
    """Arithmetic contributions. Keep all costs, even when the model is unavailable."""
    rows = frame.iloc[1:]
    valid = rows.specific_gross.notna()
    if not valid.any():
        return {"specific_days": 0}
    net = rows.specific_gross.fillna(0) - rows.specific_cost
    vol = net.std()
    risk_stats = {"mean_abs_"+key: float(rows[key].abs().mean()) for key in rows
                  if key.startswith("active_") or key == "max_industry_deviation"}
    return dict(specific_days=int(valid.sum()), specific_valid_rate=float(valid.mean()),
                specific_coverage=float(rows.specific_coverage.mean()),
                specific_gross=float(rows.specific_gross.sum()),
                specific_trade=float(rows.specific_trade.sum()),
                specific_cost=float(rows.specific_cost.sum()),
                specific_slippage=float(rows.specific_slippage.sum()),
                net_specific=float(net.sum()),
                net_specific_ir=float(net.mean()/vol*np.sqrt(252)) if vol > 0 else None, **risk_stats)
