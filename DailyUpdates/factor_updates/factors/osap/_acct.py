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
    frame = _attach_industry(panel, industry)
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
    frame["abnormal_accruals"] = _abnormal(frame)


def _abnormal(frame: pd.DataFrame) -> pd.Series:
    avg = _avg_at(frame)
    y = safe_div(column(frame, "ni_ttm") - column(frame, "ocf_ttm"), avg)
    lag_at = column(frame, "at_l1")
    x1 = safe_div(pd.Series(1.0, index=frame.index), lag_at)
    x2 = safe_div(column(frame, "rev_ttm") - column(frame, "rev_ttm_l1"), lag_at)
    x3 = safe_div(column(frame, "ppe"), lag_at)
    out = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    design = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "g": frame["industry"], "year": frame["year"]})
    for (_, _), part in design.groupby(["g", "year"], sort=False):
        mask = part[["y", "x1", "x2", "x3"]].notna().all(axis=1)
        if int(mask.sum()) < 8:
            continue
        yy = part.loc[mask, "y"].to_numpy(dtype=np.float64)
        xx = np.column_stack(
            [
                np.ones(int(mask.sum())),
                part.loc[mask, ["x1", "x2", "x3"]].to_numpy(dtype=np.float64),
            ]
        )
        beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)
        out.loc[part.index[mask.to_numpy()]] = yy - xx @ beta
    return out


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
    frame["mean_rank_rev_growth"] = _mean_rank(frame)
    tax = column(frame, "tax_ttm")
    ni = column(frame, "ni_ttm")
    ratio = safe_div(tax, _TAX_RATE * ni)
    ratio = ratio.where(~((ni < 0) & (tax > 0)), 1.0)
    frame["tax"] = ratio
    frame["ch_tax"] = safe_div(
        column(frame, "tax_q") - column(frame, "tax_q_l4"),
        column(frame, "at_l1"),
    )
    frame["herf"] = _herf(frame)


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


def _mean_rank(frame: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    annual = frame["annual"].fillna(False)
    if not annual.any():
        return out
    part = frame.loc[annual, ["ts_code", "end_date", "year", "rev_ttm", "rev_ttm_l1"]].copy()
    part["g"] = safe_div(column(part, "rev_ttm"), column(part, "rev_ttm_l1")) - 1.0
    part["rk"] = part.groupby("year")["g"].rank(pct=True)
    part = part.sort_values(["ts_code", "end_date"], kind="mergesort")
    weights = (5, 4, 3, 2, 1)
    num = pd.Series(0.0, index=part.index)
    den = pd.Series(0.0, index=part.index)
    rank = part.groupby("ts_code", sort=False)["rk"]
    for lag, weight in enumerate(weights, start=1):
        shifted = rank.shift(lag)
        num = num + shifted.fillna(0) * weight
        den = den + shifted.notna() * weight
    score = safe_div(num, den).where(den.eq(15))
    out.loc[score.index] = score
    return out


def _herf(frame: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    annual = frame["annual"].fillna(False) & frame["industry"].ne("ALL")
    sales = column(frame, "rev_ttm").where(annual & column(frame, "rev_ttm").gt(0))
    if not sales.notna().any():
        return out
    grouped = pd.DataFrame(
        {"industry": frame["industry"], "year": frame["year"], "sales": sales}
    )
    total = grouped.groupby(["industry", "year"])["sales"].transform("sum")
    share = safe_div(grouped["sales"], total)
    hhi = share.pow(2).groupby([grouped["industry"], grouped["year"]]).sum()
    table = hhi.rename("hhi").reset_index().sort_values(["industry", "year"])
    table["hhi3"] = table.groupby("industry")["hhi"].transform(
        lambda series: series.rolling(3, min_periods=1).mean()
    )
    lookup = table.set_index(["industry", "year"])["hhi3"]
    keys = pd.MultiIndex.from_arrays([frame["industry"], frame["year"]])
    filled = pd.Series(lookup.reindex(keys).to_numpy(), index=frame.index)
    return filled.where(annual & column(frame, "rev_ttm").gt(0))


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

    roa_med = _group_median(frame, roa, annual)
    cfo = safe_div(ocf, at)
    cfo_med = _group_median(frame, cfo, annual)
    rd = safe_div(column(frame, "rd_ttm").fillna(0), at)
    rd_med = _group_median(frame, rd, annual)
    capex = safe_div(column(frame, "capex_ttm").fillna(0), at)
    capex_med = _group_median(frame, capex, annual)
    earn_vol = _annual_std(frame, roa)
    vol_med = _group_median(frame, earn_vol, annual)
    sale_g = safe_div(column(frame, "rev_ttm"), column(frame, "rev_ttm_l1")) - 1
    sale_vol = _annual_std(frame, sale_g)
    sale_med = _group_median(frame, sale_vol, annual)
    ms = (
        roa.gt(roa_med).astype(float)
        + cfo.gt(cfo_med).astype(float)
        + ocf.gt(ni).astype(float)
        + earn_vol.lt(vol_med).astype(float)
        + sale_vol.lt(sale_med).astype(float)
        + rd.gt(rd_med).astype(float)
        + capex.gt(capex_med).astype(float)
    )
    frame["ms_score"] = ms.where(annual & roa.notna() & cfo.notna())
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


def _group_median(frame: pd.DataFrame, values: pd.Series, mask: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    part = pd.DataFrame(
        {
            "industry": frame.loc[mask, "industry"],
            "year": frame.loc[mask, "year"],
            "v": values.loc[mask],
        }
    )
    if part.empty:
        return out
    med = part.groupby(["industry", "year"])["v"].transform("median")
    out.loc[part.index] = med.to_numpy()
    return out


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
