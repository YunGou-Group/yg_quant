#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可用财报字段复现的 OSAP 会计因子。只读已有行情和三大报表。"""

from __future__ import annotations

from ._engine import extract_acct, install

_BASE = ("close", "total_mv")
_ANN = ("close", "total_mv", "pct_chg")


def _spec(key: str, desc: str, deps=_BASE, lookback: int = 40):
    return (f"osap_{key}", key, desc, lookback, deps)


_SPECS = [
    _spec("accruals", "Sloan 应计：流动资产变动减去现金、流动负债，加回短债并减去应交税，除以平均总资产。"),
    _spec("abnormal_accruals", "行业年度横截面回归的应计残差。固定资产用净额。样本不足 8 只时为空。"),
    _spec("pct_acc", "净利润减经营现金流，再除以净利润绝对值，分母至少 0.01 元。"),
    _spec("pct_tot_acc", "总应计占净利润。回购用库存股增加额近似，缺现金流行则空。"),
    _spec("total_accruals", "1988 年后总应计：利润减三类现金流，加股权融资、减回购和分红，除以滞后总资产。"),
    _spec("noa", "净经营资产：股东权益加有息负债，减现金和交易性金融资产，除以滞后总资产。"),
    _spec("dnoa", "净经营资产变动除以滞后总资产。"),
    _spec("ch_nwc", "经营性营运资本变动除以平均总资产。"),
    _spec("ch_nncoa", "非流动净经营资产变动除以平均总资产。"),
    _spec("del_coa", "流动经营资产变动除以平均总资产。"),
    _spec("del_col", "流动经营负债变动除以平均总资产。"),
    _spec("gr_ltnoa", "净经营资产增长减去 Sloan 应计。"),
    _spec("ch_inv", "存货变动除以平均总资产。"),
    _spec("invest_ppe_inv", "净固定资产与存货的变动除以滞后总资产。"),
    _spec("del_lti", "长期投资变动除以平均总资产。"),
    _spec("cash", "货币资金除以总资产。"),
    _spec("tang", "资产有形性。固定资产用净额，应收含应收票据。"),
    _spec("del_equ", "股东权益变动除以平均总资产。"),
    _spec("del_finl", "有息负债变动除以平均总资产。"),
    _spec("del_net_fin", "金融净资产变动除以平均总资产。"),
    _spec("net_debt_finance", "债务净融资除以平均总资产。绝对值大于 1 记为空。"),
    _spec("net_equity_finance", "股权融资减库存股增加额，除以平均总资产。绝对值大于 1 记为空。"),
    _spec("xfin", "股权净融资减分红再加债务净融资，除以期末总资产。"),
    _spec("debt_issuance", "债务净现金流为正记 1，否则记 0。没有现金流时为空。"),
    _spec("composite_debt_issuance", "有息负债相对五年前的对数变化。两端都要大于 0。"),
    _spec("gp", "毛利：营业收入减营业成本，除以总资产。流量用 TTM。"),
    _spec("oper_prof", "经营利润除以正的账面权益。销售管理费用和财务费用缺失时按 0。"),
    _spec("cb_oper_prof", "现金基础经营利润除以总资产。缺的变动项按 0，研发缺失按 0。"),
    _spec("op_leverage", "营业成本加销售管理费用，除以总资产。"),
    _spec("ch_asset_turnover", "资产周转率相对去年的变化。"),
    _spec("gr_sale_to_gr_inv", "收入增长减去存货增长。缺两年前时退回一年前。"),
    _spec("gr_sale_to_gr_overhead", "收入增长减去销售管理费用增长。"),
    _spec("mean_rank_rev_growth", "年报收入增长的横截面排名，过去五年按 5 到 1 加权。五年不齐为空。"),
    _spec("tax", "所得税费用除以净利润的 25%。利润为负且税额为正时记 1。"),
    _spec("ch_tax", "单季所得税相对四个季度前的变动，除以滞后总资产。"),
    _spec("earnings_surprise", "单季净利润变动相对前八个季度的标准化未预期盈余。"),
    _spec("revenue_surprise", "单季收入的标准化未预期变动。收入不除以股本，波动率已去掉量纲。"),
    _spec("num_earn_increase", "单季净利润连续超过去年同季的季度数，最多 8，中断后重计。"),
    _spec("earnings_consistency", "盈利增长方向连续且幅度小于 6 时，取最多 16 个季度的均值。"),
    _spec(
        "announcement_return",
        "财报公告前一交易日到公告后两个交易日的市值加权超额收益。",
        _ANN,
    ),
    _spec("am", "总资产除以总市值。报表元先换成万元。"),
    _spec("net_debt_price", "有息负债减货币资金，再除以总市值。"),
    _spec("ebm", "企业账面价值除以企业市值。分子是权益加现金减有息负债。"),
    _spec("bpebm", "权益市值比减去企业账面市值比。"),
    _spec(
        "equity_duration",
        "权益久期。ROE 持续性 0.57，增长持续性 0.24，折现率 12%，长期增长 6%。",
    ),
    _spec("accruals_bm", "高应计且低账面市值比记 1，低应计且高账面市值比记 0，其余为空。"),
    _spec("ps", "Piotroski F 分数。吸收投资现金流大于 0 才记为增发。只在年报上给分。"),
    _spec("ms", "Mohanram G 分数，不含广告支出，满分 7。只保留账面市值比处于低一半的股票。"),
    _spec("oscore", "Ohlson 破产分数，去掉 GNP 平减项。资产按元取对数。"),
    _spec("herf", "行业收入集中度的三年均值。行业用二级，没有则用一级。无法归类的不计算。"),
]

install(globals(), __name__, _SPECS, extract_acct)
