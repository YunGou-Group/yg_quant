#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按需读取已有 SQLite。只取因子要用的列，缺表时返回空表。"""

from __future__ import annotations

import sqlite3
from typing import Dict, Optional, Sequence

import pandas as pd

_META = ("symbol", "ann_date", "end_date", "report_type", "update_flag")
_TABLES = {
    "income": _META
    + (
        "revenue",
        "oper_cost",
        "sell_exp",
        "admin_exp",
        "rd_exp",
        "income_tax",
        "n_income",
        "fin_exp",
    ),
    "balancesheet": _META
    + (
        "total_assets",
        "total_cur_assets",
        "total_cur_liab",
        "money_cap",
        "st_borr",
        "st_bonds_payable",
        "non_cur_liab_due_1y",
        "lt_borr",
        "bond_payable",
        "taxes_payable",
        "inventories",
        "accounts_receiv",
        "notes_receiv",
        "acct_payable",
        "notes_payable",
        "fix_assets",
        "total_hldr_eqy_exc_min_int",
        "lt_eqt_invest",
        "htm_invest",
        "fa_avail_for_sale",
        "debt_invest",
        "oth_debt_invest",
        "trad_asset",
        "prepayment",
        "deferred_inc",
        "contract_liab",
        "acc_exp",
        "total_liab",
        "total_nca",
        "total_ncl",
        "treasury_share",
    ),
    "cashflow": _META
    + (
        "n_cashflow_act",
        "n_cashflow_inv_act",
        "n_cash_flows_fnc_act",
        "c_pay_acq_const_fiolta",
        "c_recp_borrow",
        "proc_issue_bonds",
        "c_prepay_amt_borr",
        "c_recp_cap_contrib",
        "incl_dvd_profit_paid_sc_ms",
    ),
}


def load_statements() -> Dict[str, pd.DataFrame]:
    connection = _connect()
    if connection is None:
        return {}
    try:
        return {name: _read(connection, name, cols) for name, cols in _TABLES.items()}
    finally:
        connection.close()


def load_industry() -> pd.DataFrame:
    connection = _connect()
    if connection is None:
        return pd.DataFrame(columns=["ts_code", "industry", "in_date", "out_date"])
    try:
        if not _has_table(connection, "industry_member"):
            return pd.DataFrame(columns=["ts_code", "industry", "in_date", "out_date"])
        frame = pd.read_sql_query(
            """
            SELECT symbol AS ts_code,
                   COALESCE(NULLIF(l2_code, ''), NULLIF(l1_code, '')) AS industry,
                   in_date, out_date
            FROM industry_member
            """,
            connection,
        )
    finally:
        connection.close()
    return frame


def load_list_dates() -> pd.Series:
    connection = _connect()
    empty = pd.Series(dtype="object")
    if connection is None:
        return empty
    try:
        if not _has_table(connection, "stock_basic"):
            return empty
        frame = pd.read_sql_query(
            "SELECT symbol AS ts_code, list_date FROM stock_basic", connection
        )
    finally:
        connection.close()
    if frame.empty:
        return empty
    return frame.drop_duplicates("ts_code").set_index("ts_code")["list_date"]


def _connect() -> Optional[sqlite3.Connection]:
    from yg_quant_repo import default_db_path

    path = default_db_path()
    if not path.is_file():
        return None
    return sqlite3.connect(str(path))


def _has_table(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _read(
    connection: sqlite3.Connection, table: str, wanted: Sequence[str]
) -> pd.DataFrame:
    if not _has_table(connection, table):
        return pd.DataFrame()
    present = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({table})")
    }
    cols = [name for name in wanted if name in present]
    if "symbol" not in cols or "end_date" not in cols:
        return pd.DataFrame()
    quoted = ", ".join(f'"{name}"' for name in cols)
    return pd.read_sql_query(f"SELECT {quoted} FROM {table}", connection)
