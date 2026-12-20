#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""会计类 OSAP 信号。金额单位是元，横截面在报告期上完成。"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ._common import column, events_from_values, finite, merge_asof_by_code, safe_div

_ROE_RHO = 0.57
_GROWTH_RHO = 0.24
_COST = 0.12
_LONG_GROWTH = 0.06
_TAX_RATE = 0.25


def signal_frame(panel: pd.DataFrame, industry: Optional[pd.DataFrame]) -> pd.DataFrame:
    frame = panel
    if frame.empty:
        return frame
    work = frame.sort_values(["ts_code", "end_date"], kind="mergesort").reset_index(drop=True)
    _fill_ratios(work)
    _fill_accruals(work)
    _fill_financing(work)
    _fill_profit(work)
    _fill_surprise(work)
    _fill_scores(work)
    _fill_duration(work)
    if "_emit" in work:
        work = work.loc[work["_emit"]].copy()
        work["ts_code"] = work.pop("_symbol")
        work = work.drop(columns="_emit")
    work = _attach_industry(work, industry).reset_index(drop=True)
    _peer_signals(work)
    return work


def events_for(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty or key not in frame.columns:
        return pd.DataFrame(columns=["ts_code", "ann_date", "end_date", "value"])
    return events_from_values(frame, frame[key])


def _attach_industry(panel: pd.DataFrame, industry: Optional[pd.DataFrame]) -> pd.DataFrame:
    out = panel.copy()
    out["industry"] = "ALL"
    if industry is None or industry.empty or out.empty:
        return out
    members = industry.copy()
    if "ts_code" not in members.columns and "symbol" in members.columns:
        members = members.rename(columns={"symbol": "ts_code"})
    members["ts_code"] = members["ts_code"].astype(str)
    members["in_date"] = pd.to_datetime(members["in_date"], errors="coerce")
    if "out_date" in members.columns:
        members["out_date"] = pd.to_datetime(members["out_date"], errors="coerce")
    else:
        members["out_date"] = pd.NaT
    members = members.dropna(subset=["in_date"])
    if members.empty:
        return out
    left = out.drop(columns=["industry"])
    merged = merge_asof_by_code(left, members, "ann_date", "in_date")
    if merged.empty:
        return out
    expired = merged["out_date"].notna() & (merged["out_date"] < merged["ann_date"])
    code = merged["industry"].astype(str)
    code = code.where(~expired & merged["industry"].notna() & code.ne("") & code.ne("nan"), "ALL")
    merged["industry"] = code
    return merged.drop(columns=["in_date", "out_date"], errors="ignore")


def _avg_at(frame: pd.DataFrame) -> pd.Series:
    return (column(frame, "at") + column(frame, "at_l1")) / 2.0


def _change(frame: pd.DataFrame, name: str) -> pd.Series:
    return column(frame, name) - column(frame, f"{name}_l1")


def _fill_ratios(frame: pd.DataFrame) -> None:
    at = column(frame, "at")
    avg = _avg_at(frame)
    at_l1 = column(frame, "at_l1")
    noa = _noa(frame)
    noa_l1 = _noa_lag(frame)
    nwc = (column(frame, "ca") - column(frame, "cash")) - (
        column(frame, "cl") - column(frame, "std")
    )
    nwc_l1 = (column(frame, "ca_l1") - column(frame, "cash_l1")) - (
        column(frame, "cl_l1") - column(frame, "std_l1")
    )
    nncoa = _nncoa(frame)
    nncoa_l1 = _nncoa_lag(frame)
    frame["noa"] = safe_div(noa, at_l1)
    frame["dnoa"] = safe_div(noa - noa_l1, at_l1)
    frame["ch_nwc"] = safe_div(nwc - nwc_l1, avg)
    frame["ch_nncoa"] = safe_div(nncoa - nncoa_l1, avg)
    frame["del_coa"] = safe_div(
        _change(frame, "ca") - _change(frame, "cash"), avg
    )
    frame["del_col"] = safe_div(
        _change(frame, "cl") - _change(frame, "std"), avg
    )
    frame["del_equ"] = safe_div(_change(frame, "eq"), avg)
    frame["del_lti"] = safe_div(_change(frame, "ivao"), avg)
    frame["del_finl"] = safe_div(_change(frame, "debt"), avg)
    net_fin = column(frame, "ivst").fillna(0) + column(frame, "ivao").fillna(0) - column(
        frame, "debt"
    ).fillna(0)
    net_fin_l1 = column(frame, "ivst_l1").fillna(0) + column(frame, "ivao_l1").fillna(0) - column(
        frame, "debt_l1"
    ).fillna(0)
    frame["del_net_fin"] = safe_div(net_fin - net_fin_l1, avg).where(
        column(frame, "at").notna() & column(frame, "at_l1").notna()
    )
    frame["ch_inv"] = safe_div(_change(frame, "inv"), avg)
    frame["invest_ppe_inv"] = safe_div(
        _change(frame, "ppe") + _change(frame, "inv"), at_l1
    )
    raw_cash = column(frame, "cash")
    tang_num = (
        raw_cash.fillna(0)
        + 0.715 * column(frame, "rec").fillna(0)
        + 0.547 * column(frame, "inv").fillna(0)
        + 0.535 * column(frame, "ppe").fillna(0)
    )
    tang_ok = (
        raw_cash.notna()
        | column(frame, "rec").notna()
        | column(frame, "inv").notna()
        | column(frame, "ppe").notna()
    )
    frame["tang"] = safe_div(tang_num.where(tang_ok), at)
    accruals = safe_div(
        _change(frame, "ca")
        - _change(frame, "cash")
        - _change(frame, "cl")
        + _change(frame, "std")
        - _change(frame, "taxp"),
        avg,
    )
    frame["accruals"] = accruals
    frame["gr_ltnoa"] = finite(safe_div(noa - noa_l1, avg) - accruals)
    frame["cash_piece"] = raw_cash
    frame["debt_piece"] = column(frame, "debt")
    frame["eq_piece"] = column(frame, "eq")
    frame["at_piece"] = at
    frame["cash"] = safe_div(raw_cash, at)


def _noa(frame: pd.DataFrame) -> pd.Series:
    eq = column(frame, "eq")
    return (
        eq
        + column(frame, "debt").fillna(0)
        - column(frame, "cash").fillna(0)
        - column(frame, "ivst").fillna(0)
    ).where(eq.notna())


def _noa_lag(frame: pd.DataFrame) -> pd.Series:
    eq = column(frame, "eq_l1")
    return (
        eq
        + column(frame, "debt_l1").fillna(0)
        - column(frame, "cash_l1").fillna(0)
        - column(frame, "ivst_l1").fillna(0)
    ).where(eq.notna())


def _nncoa(frame: pd.DataFrame) -> pd.Series:
    return (
        column(frame, "at")
        - column(frame, "ca")
        - column(frame, "ivao").fillna(0)
        - (
            column(frame, "liab")
            - column(frame, "std").fillna(0)
            - column(frame, "ltd").fillna(0)
        )
    ).where(column(frame, "at").notna() & column(frame, "ca").notna() & column(frame, "liab").notna())


def _nncoa_lag(frame: pd.DataFrame) -> pd.Series:
    return (
        column(frame, "at_l1")
        - column(frame, "ca_l1")
        - column(frame, "ivao_l1").fillna(0)
        - (
            column(frame, "liab_l1")
            - column(frame, "std_l1").fillna(0)
            - column(frame, "ltd_l1").fillna(0)
        )
    ).where(
        column(frame, "at_l1").notna()
        & column(frame, "ca_l1").notna()
        & column(frame, "liab_l1").notna()
    )


def _fill_accruals(frame: pd.DataFrame) -> None:
    ni = column(frame, "ni_ttm")
    ocf = column(frame, "ocf_ttm")
    denom = ni.abs().where(ni.abs() >= 0.01, 0.01).where(ni.notna())
    frame["pct_acc"] = safe_div(ni - ocf, denom)
    repurchase = _change(frame, "treas").clip(lower=0).fillna(0)
    issue = column(frame, "eq_issue_ttm").fillna(0)
    dvd = column(frame, "dvd_ttm").fillna(0)
    invcf = column(frame, "invcf_ttm")
    fnc = column(frame, "fnc_ttm")
    cf_ok = ocf.notna() | fnc.notna() | invcf.notna()
    pct_tot = ni - (repurchase - issue + dvd + ocf.fillna(0) + fnc.fillna(0) + invcf.fillna(0))
    frame["pct_tot_acc"] = safe_div(pct_tot, denom).where(cf_ok)
    frame["total_accruals"] = safe_div(
        ni - ocf.fillna(0) - invcf.fillna(0) - fnc.fillna(0) + issue - repurchase - dvd,
        column(frame, "at_l1"),
    ).where(cf_ok & ni.notna())


def _fill_financing(frame: pd.DataFrame) -> None:
    borrow = column(frame, "borrow_ttm").fillna(0)
    bonds = column(frame, "bond_issue_ttm").fillna(0)
    repay = column(frame, "repay_ttm").fillna(0)
    cf_ok = (
        column(frame, "ocf_ttm").notna()
        | column(frame, "fnc_ttm").notna()
        | column(frame, "borrow_ttm").notna()
        | column(frame, "repay_ttm").notna()
        | column(frame, "eq_issue_ttm").notna()
    )
    debt_net = (borrow + bonds - repay).where(cf_ok)
    avg = _avg_at(frame)
    net_debt = safe_div(debt_net, avg)
    frame["net_debt_finance"] = net_debt.where(net_debt.abs() <= 1)
    repurchase = _change(frame, "treas").clip(lower=0).fillna(0)
    equity_net = (column(frame, "eq_issue_ttm").fillna(0) - repurchase).where(cf_ok)
    net_eq = safe_div(equity_net, avg)
    frame["net_equity_finance"] = net_eq.where(net_eq.abs() <= 1)
    xfin = safe_div(
        equity_net - column(frame, "dvd_ttm").fillna(0) + debt_net,
        column(frame, "at"),
    )
    frame["xfin"] = xfin.where(cf_ok)
    issued = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    issued = issued.where(~cf_ok, (debt_net > 0).astype(float))
    frame["debt_issuance"] = issued
    debt = column(frame, "debt")
    debt_l5 = column(frame, "debt_l5")
    frame["composite_debt_issuance"] = finite(np.log(debt) - np.log(debt_l5)).where(
        (debt > 0) & (debt_l5 > 0)
    )


def _fill_profit(frame: pd.DataFrame) -> None:
    rev = column(frame, "rev_ttm")
    cogs = column(frame, "cogs_ttm")
    at = column(frame, "at")
    eq = column(frame, "eq")
    xsga = column(frame, "xsga_ttm")
    frame["gp"] = safe_div(rev - cogs, at).where(rev.notna() & cogs.notna())
    frame["oper_prof"] = safe_div(
        rev - cogs - xsga.fillna(0) - column(frame, "fin_exp_ttm").fillna(0),
        eq,
    ).where(rev.notna() & cogs.notna() & eq.gt(0))
    change_wc = (
        _change(frame, "rec").fillna(0)
        + _change(frame, "inv").fillna(0)
        + _change(frame, "prepay").fillna(0)
        - _change(frame, "defrev").fillna(0)
        - _change(frame, "pay").fillna(0)
        - _change(frame, "accexp").fillna(0)
    )
    cb = rev - cogs - (xsga.fillna(0) - column(frame, "rd_ttm").fillna(0)) - change_wc
    frame["cb_oper_prof"] = safe_div(cb, at).where(rev.notna() & cogs.notna())
    frame["op_leverage"] = safe_div(cogs.fillna(0) + xsga.fillna(0), at).where(
        cogs.notna() | xsga.notna()
    )
    turn = safe_div(rev, _avg_at(frame))
    turn_l1 = safe_div(
        column(frame, "rev_ttm_l1"),
        (column(frame, "at_l1") + column(frame, "at_l2")) / 2.0,
    )
    frame["ch_asset_turnover"] = finite(turn - turn_l1)
    frame["gr_sale_to_gr_inv"] = _growth_gap(frame, "rev_ttm", "inv")
    frame["gr_sale_to_gr_overhead"] = _growth_gap(frame, "rev_ttm", "xsga_ttm")
    tax = column(frame, "tax_ttm")
    ni = column(frame, "ni_ttm")
    ratio = safe_div(tax, _TAX_RATE * ni)
    ratio = ratio.where(~((ni < 0) & (tax > 0)), 1.0)
    frame["tax"] = ratio
    frame["ch_tax"] = safe_div(
        column(frame, "tax_q") - column(frame, "tax_q_l4"),
        column(frame, "at_l1"),
    )


def _growth_gap(frame: pd.DataFrame, left: str, right: str) -> pd.Series:
    def growth(name: str) -> pd.Series:
        cur = column(frame, name)
        lag1 = column(frame, f"{name}_l1")
        lag2 = column(frame, f"{name}_l2")
        base = (lag1 + lag2) / 2.0
        base = base.where(lag2.notna(), lag1)
        return safe_div(cur, base) - 1.0

    # xsga_ttm 的两年滞后列名是 xsga_ttm_l1，不是 xsga_l1。
    if left.endswith("_ttm") or right.endswith("_ttm"):
        return finite(growth(left) - growth(right))
    return finite(growth(left) - growth(right))


def _fill_surprise(frame: pd.DataFrame) -> None:
    ordered = frame.sort_values(["ts_code", "end_date"], kind="mergesort")
    delta_ni = column(ordered, "ni_q") - column(ordered, "ni_q_l4")
    delta_rev = column(ordered, "rev_q") - column(ordered, "rev_q_l4")
    frame["earnings_surprise"] = _sue(ordered, delta_ni).reindex(frame.index)
    frame["revenue_surprise"] = _sue(ordered, delta_rev).reindex(frame.index)
    higher = column(ordered, "ni_q").gt(column(ordered, "ni_q_l4")) & column(
        ordered, "ni_q"
    ).notna() & column(ordered, "ni_q_l4").notna()
    frame["num_earn_increase"] = _streak(ordered["ts_code"], higher).reindex(frame.index)
    growth = safe_div(
        column(ordered, "ni_q") - column(ordered, "ni_q_l4"),
        (column(ordered, "ni_q_l4") + column(ordered, "ni_q_l8")) / 2.0,
    )
    growth_lag = growth.groupby(ordered["ts_code"], sort=False).shift(4)
    consistent = growth.where(
        growth.notna()
        & growth_lag.notna()
        & (np.sign(growth) == np.sign(growth_lag))
        & growth.abs().lt(6)
    )
    rolled = (
        consistent.groupby(ordered["ts_code"], sort=False)
        .rolling(16, min_periods=4)
        .mean()
        .reset_index(level=0, drop=True)
    )
    frame["earnings_consistency"] = rolled.reindex(frame.index)


def _sue(frame: pd.DataFrame, delta: pd.Series) -> pd.Series:
    grouped = delta.groupby(frame["ts_code"], sort=False)
    drift = grouped.shift(1).groupby(frame["ts_code"], sort=False).rolling(8, min_periods=6).mean()
    scale = grouped.shift(1).groupby(frame["ts_code"], sort=False).rolling(8, min_periods=6).std()
    drift = drift.reset_index(level=0, drop=True)
    scale = scale.reset_index(level=0, drop=True)
    return safe_div(delta - drift, scale)


def _streak(codes: pd.Series, flags: pd.Series) -> pd.Series:
    out = np.zeros(len(flags), dtype=np.float64)
    running = 0
    prev = None
    for i, (code, flag) in enumerate(zip(codes.to_numpy(), flags.fillna(False).to_numpy())):
        if code != prev:
            running = 0
            prev = code
        running = min(running + 1, 8) if flag else 0
        out[i] = running
    return pd.Series(out, index=flags.index)


def _fill_scores(frame: pd.DataFrame) -> None:
    annual = frame["annual"].fillna(False)
    ni = column(frame, "ni_ttm")
    ocf = column(frame, "ocf_ttm")
    at = column(frame, "at")
    at_l1 = column(frame, "at_l1")
    roa = safe_div(ni, at)
    roa_l1 = safe_div(column(frame, "ni_ttm_l1"), at_l1)
    lev = safe_div(column(frame, "ltd"), at)
    lev_l1 = safe_div(column(frame, "ltd_l1"), at_l1)
    current = safe_div(column(frame, "ca"), column(frame, "cl"))
    current_l1 = safe_div(column(frame, "ca_l1"), column(frame, "cl_l1"))
    margin = safe_div(column(frame, "rev_ttm") - column(frame, "cogs_ttm"), column(frame, "rev_ttm"))
    margin_l1 = safe_div(
        column(frame, "rev_ttm_l1") - column(frame, "cogs_ttm_l1"),
        column(frame, "rev_ttm_l1"),
    )
    turn = safe_div(column(frame, "rev_ttm"), at)
    turn_l1 = safe_div(column(frame, "rev_ttm_l1"), at_l1)
    flags = [
        ni.gt(0),
        ocf.gt(0),
        roa.gt(roa_l1),
        ocf.gt(ni),
        lev.lt(lev_l1),
        current.gt(current_l1),
        margin.gt(margin_l1),
        turn.gt(turn_l1),
        ~column(frame, "eq_issue_ttm").gt(0),
    ]
    score = pd.Series(0.0, index=frame.index)
    for flag in flags:
        score = score + flag.fillna(False).astype(float)
    score = score.where(annual & ni.notna() & at.notna())
    frame["ps"] = score

    frame["_earn_vol"] = _annual_std(frame, roa)
    sale_g = safe_div(column(frame, "rev_ttm"), column(frame, "rev_ttm_l1")) - 1
    frame["_sale_vol"] = _annual_std(frame, sale_g)
    liab = column(frame, "liab")
    oscore = (
        -1.32
        - 0.407 * np.log(at.where(at > 0))
        + 6.03 * safe_div(liab, at)
        - 1.43 * safe_div(column(frame, "ca") - column(frame, "cl"), at)
        + 0.076 * safe_div(column(frame, "cl"), column(frame, "ca"))
        - 1.72 * liab.gt(at).astype(float)
        - 2.37 * safe_div(ni, at)
        - 1.83 * safe_div(ocf, liab)
        + 0.285 * (ni.lt(0) & column(frame, "ni_ttm_l1").lt(0)).astype(float)
        - 0.521
        * safe_div(
            ni - column(frame, "ni_ttm_l1"),
            ni.abs() + column(frame, "ni_ttm_l1").abs(),
        )
    )
    frame["oscore"] = finite(oscore).where(at.notna() & liab.notna() & ni.notna())


def _peer_signals(frame):
    """Score each disclosure against the latest visible peers of that period.

    Same-day disclosures enter together. A peer publishing later cannot change
    an existing score. Revisions replace the earlier observation in the pool.
    """
    from collections import defaultdict

    at = column(frame, "at")
    lag_at = column(frame, "at_l1")
    rev = column(frame, "rev_ttm")
    prev = column(frame, "rev_ttm_l1")
    ni, ocf = column(frame, "ni_ttm"), column(frame, "ocf_ttm")
    design = np.column_stack([
        safe_div(ni - ocf, _avg_at(frame)), safe_div(pd.Series(1., index=frame.index), lag_at),
        safe_div(rev - prev, lag_at), safe_div(column(frame, "ppe"), lag_at),
    ])
    ms = np.column_stack([
        safe_div(ni, at), safe_div(ocf, at), safe_div(column(frame, "rd_ttm").fillna(0), at),
        safe_div(column(frame, "capex_ttm").fillna(0), at), -frame.pop("_earn_vol"), -frame.pop("_sale_vol"),
    ])
    cash_profit = (ocf > ni).to_numpy()
    growth = (safe_div(rev, prev) - 1.).to_numpy()
    sales = rev.to_numpy()
    codes = frame.ts_code.to_numpy()
    periods = frame.end_date.dt.strftime("%Y%m%d").astype(int).to_numpy()
    groups = frame.industry.to_numpy()
    abnormal, herf, ranks, score = np.full((4, len(frame)), np.nan)
    peers, year_growth = defaultdict(dict), defaultdict(dict)
    ranked, concentration, industries = {}, {}, {}
    ordered = frame.sort_values("ann_date", kind="stable")
    for _, daily in ordered.groupby("ann_date", sort=False):
        batches = defaultdict(list)
        updated = set()
        for i in daily.index:
            code, period, group = codes[i], periods[i], groups[i]
            old = industries.get((code, period))
            if old is not None and old != group:
                peers[old, period].pop(code, None)
                batches.setdefault((old, period), [])  # update the former industry as well
            industries[code, period] = group
            peers[group, period][code] = i
            batches[group, period].append(i)
            if period % 10000 == 1231:
                year_growth[period][code] = growth[i]
                updated.add(period)
        for period in updated:
            g = pd.Series(year_growth[period])
            ranked[period] = g.rank(pct=True).to_dict()
        for (group, period), batch in sorted(batches.items(), key=lambda item: item[0][1]):
            idx = np.fromiter(peers[group, period].values(), dtype=int)
            new = np.asarray(batch, dtype=int)
            valid = np.isfinite(design[idx]).all(axis=1)
            if valid.sum() >= 8 and len(new):
                yx = design[idx[valid]]
                x = np.column_stack([np.ones(len(yx)), yx[:, 1:]])
                beta = np.linalg.lstsq(x, yx[:, 0], rcond=None)[0]
                abnormal[new] = design[new, 0] - beta[0] - design[new, 1:] @ beta[1:]
            if period % 10000 != 1231:
                continue
            values = sales[idx]
            values = values[np.isfinite(values) & (values > 0)]
            if len(values) and group != "ALL":
                concentration[group, period] = ((values / values.sum()) ** 2).sum()
            else:
                concentration.pop((group, period), None)
            if not len(new):
                continue
            past = [concentration[group, p] for p in (period, period - 10000, period - 20000)
                    if (group, p) in concentration]
            if past:
                herf[new[sales[new] > 0]] = np.mean(past)
            sample = ms[idx]
            valid_cols = np.isfinite(sample).any(axis=0)
            med = np.full(ms.shape[1], np.nan)
            med[valid_cols] = np.nanmedian(sample[:, valid_cols], axis=0)
            ok = new[np.isfinite(ms[new, :2]).all(axis=1)]
            score[ok] = (ms[ok] > med).sum(axis=1) + cash_profit[ok]
            for i in new:
                ranks[i] = sum((6 - k) * ranked.get(period - k * 10000, {}).get(codes[i], np.nan)
                               for k in range(1, 6)) / 15.
    frame["abnormal_accruals"] = abnormal
    frame["herf"] = herf
    frame["mean_rank_rev_growth"] = ranks
    frame["ms_score"] = score


def _annual_std(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    annual = frame["annual"].fillna(False)
    part = pd.DataFrame(
        {"ts_code": frame.loc[annual, "ts_code"], "v": values.loc[annual]}
    ).sort_values("ts_code")
    if part.empty:
        return out
    # 与年报行同一顺序。frame 里年报未必按股票连续，按原 index 对齐。
    ordered = frame.loc[annual, ["ts_code", "end_date"]].copy()
    ordered["v"] = values.loc[annual]
    ordered = ordered.sort_values(["ts_code", "end_date"], kind="mergesort")
    rolled = (
        ordered.groupby("ts_code", sort=False)["v"]
        .rolling(4, min_periods=3)
        .std()
        .reset_index(level=0, drop=True)
    )
    out.loc[rolled.index] = rolled
    return out


def _fill_duration(frame: pd.DataFrame) -> None:
    roe = safe_div(column(frame, "ni_ttm"), column(frame, "eq_l1"))
    growth = safe_div(column(frame, "rev_ttm"), column(frame, "rev_ttm_l1")) - 1.0
    growth = growth.fillna(0).clip(-0.5, 1.0)
    book = column(frame, "eq")
    roe_t = _ROE_RHO * roe + _COST * (1 - _ROE_RHO)
    growth_t = _GROWTH_RHO * growth + _LONG_GROWTH * (1 - _GROWTH_RHO)
    prev_book = book
    md = pd.Series(0.0, index=frame.index)
    pv = pd.Series(0.0, index=frame.index)
    for year in range(1, 11):
        if year > 1:
            roe_t = _ROE_RHO * roe_t + _COST * (1 - _ROE_RHO)
            growth_t = _GROWTH_RHO * growth_t + _LONG_GROWTH * (1 - _GROWTH_RHO)
        next_book = prev_book * (1 + growth_t)
        cash = prev_book - next_book + prev_book * roe_t
        discount = (1 + _COST) ** year
        md = md + year * cash / discount
        pv = pv + cash / discount
        prev_book = next_book
    ok = frame["annual"].fillna(False) & book.gt(0) & roe.notna()
    frame["duration_md"] = md.where(ok)
    frame["duration_pv"] = pv.where(ok)
