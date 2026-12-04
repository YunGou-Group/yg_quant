#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把三大报表收成一张报告期面板。流量补 TTM，存量对齐去年同期。"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from DailyUpdates.factor_updates.factors.jq._fin import _prefer_consolidated

from ._common import column, shift_year, sum_present, to_datetime

_INCOME = {
    "revenue": "rev",
    "oper_cost": "cogs",
    "sell_exp": "sell",
    "admin_exp": "admin",
    "rd_exp": "rd",
    "income_tax": "tax",
    "n_income": "ni",
    "fin_exp": "fin_exp",
}
_BALANCE = {
    "total_assets": "at",
    "total_cur_assets": "ca",
    "total_cur_liab": "cl",
    "money_cap": "cash",
    "st_borr": "st_borr",
    "st_bonds_payable": "st_bonds",
    "non_cur_liab_due_1y": "due1y",
    "lt_borr": "lt_borr",
    "bond_payable": "bond",
    "taxes_payable": "taxp",
    "inventories": "inv",
    "accounts_receiv": "ar",
    "notes_receiv": "nr",
    "acct_payable": "ap",
    "notes_payable": "npay",
    "fix_assets": "ppe",
    "total_hldr_eqy_exc_min_int": "eq",
    "lt_eqt_invest": "lti",
    "htm_invest": "htm",
    "fa_avail_for_sale": "afs",
    "debt_invest": "debt_inv",
    "oth_debt_invest": "oth_debt_inv",
    "trad_asset": "ivst",
    "prepayment": "prepay",
    "deferred_inc": "definc",
    "contract_liab": "contract_liab",
    "acc_exp": "accexp",
    "total_liab": "liab",
    "total_nca": "nca",
    "total_ncl": "ncl",
    "treasury_share": "treas",
}
_CASH = {
    "n_cashflow_act": "ocf",
    "n_cashflow_inv_act": "invcf",
    "n_cash_flows_fnc_act": "fnc",
    "c_pay_acq_const_fiolta": "capex",
    "c_recp_borrow": "borrow",
    "proc_issue_bonds": "bond_issue",
    "c_prepay_amt_borr": "repay",
    "c_recp_cap_contrib": "eq_issue",
    "incl_dvd_profit_paid_sc_ms": "dvd",
}
_LEVELS = (
    "at",
    "ca",
    "cl",
    "cash",
    "std",
    "ltd",
    "taxp",
    "inv",
    "rec",
    "pay",
    "ppe",
    "eq",
    "ivao",
    "ivst",
    "prepay",
    "defrev",
    "accexp",
    "liab",
    "treas",
    "debt",
)
_FLOWS = (
    "rev",
    "cogs",
    "xsga",
    "rd",
    "tax",
    "ni",
    "fin_exp",
    "ocf",
    "invcf",
    "fnc",
    "capex",
    "borrow",
    "bond_issue",
    "repay",
    "eq_issue",
    "dvd",
)


def prepare_panel(statements: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """合并后的报告期面板。金额仍是元。"""
    income = _clean_table(statements.get("income"), _INCOME, "inc")
    balance = _clean_table(statements.get("balancesheet"), _BALANCE, "bs")
    cash = _clean_table(statements.get("cashflow"), _CASH, "cf")
    if income.empty and balance.empty and cash.empty:
        return pd.DataFrame()
    frame = _outer_merge(income, balance, cash)
    if frame.empty:
        return frame
    frame = _derive(frame)
    frame = _attach_year_lags(frame, _LEVELS + _FLOWS, 1, "_l1")
    frame = _attach_year_lags(frame, ("rev", "inv", "xsga", "at", "debt", "eq"), 2, "_l2")
    frame = _attach_year_lags(frame, ("debt",), 5, "_l5")
    frame = _attach_prior_fiscal(frame, _FLOWS)
    frame = _add_ttm(frame, _FLOWS)
    frame = _attach_year_lags(
        frame, tuple(f"{name}_ttm" for name in _FLOWS), 1, "_l1"
    )
    frame = _attach_year_lags(frame, ("rev_ttm", "xsga_ttm"), 2, "_l2")
    frame = _add_single_quarter(frame, ("ni", "rev", "tax"))
    frame = _attach_year_lags(frame, ("ni_q", "rev_q", "tax_q"), 1, "_l4")
    frame = _attach_year_lags(frame, ("ni_q",), 2, "_l8")
    frame = frame.dropna(subset=["ann_date", "end_date", "ts_code"])
    frame = frame.sort_values(["ts_code", "end_date", "ann_date"], kind="mergesort")
    return frame.reset_index(drop=True)


def _clean_table(
    frame: Optional[pd.DataFrame],
    rename: Dict[str, str],
    ann_name: str,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    if "ts_code" not in work.columns and "symbol" in work.columns:
        work = work.rename(columns={"symbol": "ts_code"})
    if "ts_code" not in work.columns or "end_date" not in work.columns:
        return pd.DataFrame()
    work = _prefer_consolidated(work)
    work["ts_code"] = work["ts_code"].astype(str)
    work["end_date"] = to_datetime(work["end_date"])
    work["ann_date"] = to_datetime(work["ann_date"]) if "ann_date" in work.columns else pd.NaT
    if "update_flag" not in work.columns:
        work["update_flag"] = ""
    work["update_flag"] = work["update_flag"].astype(str)
    keep = ["ts_code", "end_date", "ann_date", "update_flag"]
    for source, target in rename.items():
        if source in work.columns:
            work[target] = pd.to_numeric(work[source], errors="coerce")
            keep.append(target)
    work = work.loc[work["end_date"].notna(), keep]
    work = work.sort_values(
        ["ts_code", "end_date", "ann_date", "update_flag"], kind="mergesort"
    )
    work = work.drop_duplicates(["ts_code", "end_date"], keep="last")
    work = work.rename(columns={"ann_date": ann_name})
    return work.drop(columns=["update_flag"])


def _outer_merge(
    income: pd.DataFrame, balance: pd.DataFrame, cash: pd.DataFrame
) -> pd.DataFrame:
    frame = None
    for part in (income, balance, cash):
        if part.empty:
            continue
        frame = part if frame is None else frame.merge(
            part, on=["ts_code", "end_date"], how="outer"
        )
    if frame is None or frame.empty:
        return pd.DataFrame()
    anns = [name for name in ("inc", "bs", "cf") if name in frame.columns]
    frame["ann_date"] = frame[anns].max(axis=1)
    frame["annual"] = frame["end_date"].dt.month.eq(12) & frame["end_date"].dt.day.eq(31)
    frame["year"] = frame["end_date"].dt.year
    return frame


def _derive(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["std"] = sum_present(out, ("st_borr", "st_bonds", "due1y"))
    out["ltd"] = sum_present(out, ("lt_borr", "bond"))
    out["debt"] = sum_present(out, ("std", "ltd"))
    out["rec"] = sum_present(out, ("ar", "nr"))
    out["pay"] = sum_present(out, ("ap", "npay"))
    out["ivao"] = sum_present(out, ("lti", "htm", "afs", "debt_inv", "oth_debt_inv"))
    out["defrev"] = sum_present(out, ("definc", "contract_liab"))
    out["xsga"] = sum_present(out, ("sell", "admin"))
    return out


def _attach_year_lags(
    frame: pd.DataFrame, cols: Sequence[str], years: int, suffix: str
) -> pd.DataFrame:
    use = [name for name in cols if name in frame.columns]
    if not use:
        return frame
    lag = frame[["ts_code", "end_date", *use]].copy()
    lag["end_date"] = shift_year(lag["end_date"], years)
    lag = lag.rename(columns={name: f"{name}{suffix}" for name in use})
    lag = lag.dropna(subset=["end_date"])
    return frame.merge(lag, on=["ts_code", "end_date"], how="left")


def _attach_prior_fiscal(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    use = [name for name in cols if name in frame.columns]
    if not use:
        return frame
    fiscal = frame.loc[frame["annual"], ["ts_code", "end_date", *use]].copy()
    if fiscal.empty:
        return frame
    # 2022-12-31 的年报对齐到 2023 年各季，键是当年 12-31。
    fiscal["end_key"] = shift_year(fiscal["end_date"], 1)
    fiscal = fiscal.drop(columns=["end_date"]).rename(
        columns={name: f"{name}_fy" for name in use}
    )
    fiscal = fiscal.dropna(subset=["end_key"])
    out = frame.copy()
    out["end_key"] = pd.to_datetime(
        {"year": out["end_date"].dt.year, "month": 12, "day": 31}
    )
    out = out.merge(fiscal, on=["ts_code", "end_key"], how="left")
    return out.drop(columns=["end_key"])


def _add_ttm(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = frame.copy()
    annual = out["annual"].fillna(False).to_numpy()
    for name in cols:
        if name not in out.columns:
            continue
        ytd = column(out, name)
        prior = column(out, f"{name}_l1")
        fiscal = column(out, f"{name}_fy")
        ttm = ytd.copy()
        ttm = ttm.where(annual, ytd + fiscal - prior)
        out[f"{name}_ttm"] = ttm
    return out


def _add_single_quarter(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = frame.sort_values(["ts_code", "end_date"], kind="mergesort").copy()
    prev_end = out.groupby("ts_code", sort=False)["end_date"].shift(1)
    same_year = prev_end.dt.year.eq(out["end_date"].dt.year)
    for name in cols:
        if name not in out.columns:
            continue
        ytd = column(out, name)
        prev = ytd.groupby(out["ts_code"], sort=False).shift(1)
        single = ytd.where(~same_year, ytd - prev)
        out[f"{name}_q"] = single.where(np.isfinite(single.to_numpy(dtype=np.float64)))
    return out
