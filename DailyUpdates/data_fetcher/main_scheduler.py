#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-argument entrypoint for the SQLite data scheduler."""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

for _p in Path(__file__).resolve().parents:
    if (_p / "yg_quant_repo.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break
else:
    raise RuntimeError("找不到 yg_quant 仓库根目录（缺少 yg_quant_repo.py）")
from yg_quant_repo import default_db_path, default_market_projection_dir, ensure_repo_root

ensure_repo_root()

from DailyUpdates.data_fetcher.unified_scheduler import UnifiedScheduler
from DailyUpdates.factor_updates.factor_updater import FactorUpdater
from DailyUpdates.storage.market_projection import MarketProjectionWriter
from DailyUpdates.storage.sqlite_storage import SQLiteStorage
from DailyUpdates.storage.etf_schema import (
    ETF_EXTRA_TS_CODES,
    ETF_TUSHARE_BASIC_FIELDS,
    ETF_TUSHARE_DAILY_FIELDS,
)
from DailyUpdates.storage.event_schema import event_dataset_configs
from DailyUpdates.storage.financial_schema import (
    DAILY_BASIC_BARRA_FIELDS,
    FINANCIAL_TUSHARE_FIELDS,
)


def build_dataset_config(tushare_token: str) -> dict:
    # 备用 Akshare（全市场按股拉取，比 Tushare 慢很多；验证时再解开）---
    # 可选限股票：在 daily / daily_basic / adj_factor / stk_limit / fina_indicator
    # 配置里加 'symbols': ['000001', '600000'] 做冒烟。
    # dataset_config = {
    #     "daily": {
    #         "data_source": "Akshare",
    #         "data_type": "daily",
    #         "api_name": "daily",
    #         "fields": [
    #             "ts_code",
    #             "trade_date",
    #             "open",
    #             "high",
    #             "low",
    #             "close",
    #             "pre_close",
    #             "change",
    #             "pct_chg",
    #             "vol",
    #             "amount",
    #         ],
    #         "primary_key": ["ts_code", "trade_date"],
    #         "pause_seconds": 0.2,
    #     },
    #     "daily_basic": {
    #         "data_source": "Akshare",
    #         "data_type": "daily",
    #         "api_name": "daily_basic",
    #         "fields": ["ts_code", "trade_date", *DAILY_BASIC_BARRA_FIELDS],
    #         "primary_key": ["ts_code", "trade_date"],
    #         "pause_seconds": 0.2,
    #     },
    #     "index": {
    #         "data_source": "Akshare",
    #         "data_type": "index",
    #         "api_name": "index_daily",
    #         # 上证指数 / 深证成指 / 创业板指 / 沪深300
    #         "index_list": ["000001.SH", "399001.SZ", "399006.SZ", "000300.SH"],
    #         "fields": [
    #             "ts_code",
    #             "trade_date",
    #             "open",
    #             "high",
    #             "low",
    #             "close",
    #             "pre_close",
    #             "change",
    #             "pct_chg",
    #             "vol",
    #             "amount",
    #         ],
    #         "primary_key": ["ts_code", "trade_date"],
    #         "pause_seconds": 0.2,
    #     },
    #     "sw_industry_classify": {
    #         "data_source": "Akshare",
    #         "data_type": "industry",
    #         "api_name": "index_classify",
    #         "src": "SW2021",
    #         "levels": ["L1", "L2", "L3"],
    #         "fields": [
    #             "index_code",
    #             "industry_name",
    #             "parent_code",
    #             "level",
    #             "industry_code",
    #             "is_pub",
    #             "src",
    #         ],
    #         "primary_key": ["src", "index_code"],
    #     },
    #     "sw_industry_member": {
    #         "data_source": "Akshare",
    #         "data_type": "industry",
    #         "api_name": "index_member_all",
    #         "src": "SW2021",
    #         "fields": [
    #             "l1_code",
    #             "l1_name",
    #             "l2_code",
    #             "l2_name",
    #             "l3_code",
    #             "l3_name",
    #             "ts_code",
    #             "name",
    #             "in_date",
    #             "out_date",
    #             "is_new",
    #         ],
    #         "primary_key": ["src", "ts_code", "l3_code", "in_date"],
    #     },
    #     "stock_basic": {
    #         "data_source": "Akshare",
    #         "data_type": "stock_info",
    #         "api_name": "stock_basic",
    #         "list_status": ["L", "D", "P"],
    #         "fields": [
    #             "ts_code",
    #             "symbol",
    #             "name",
    #             "area",
    #             "industry",
    #             "market",
    #             "list_date",
    #             "delist_date",
    #             "list_status",
    #         ],
    #         "primary_key": ["ts_code"],
    #     },
    #     "namechange": {
    #         "data_source": "Akshare",
    #         "data_type": "stock_info",
    #         "api_name": "namechange",
    #         "fields": [
    #             "ts_code",
    #             "name",
    #             "start_date",
    #             "end_date",
    #             "ann_date",
    #             "change_reason",
    #         ],
    #         "primary_key": ["ts_code", "start_date", "name"],
    #         "pause_seconds": 0.2,
    #     },
    #     "fina_indicator": {
    #         "data_source": "Akshare",
    #         "data_type": "financial",
    #         "api_name": "fina_indicator",
    #         "pause_seconds": 0.35,
    #         "fields": list(FINANCIAL_TUSHARE_FIELDS),
    #         "primary_key": ["ts_code", "end_date", "ann_date", "update_flag"],
    #     },
    #     # 注意：Akshare 指数成分是中证官网最新快照，不是逐日调样历史。
    #     "universe_index_weight": {
    #         "data_source": "Akshare",
    #         "data_type": "index_constituent",
    #         "api_name": "index_weight",
    #         "index_list": [
    #             "000300.SH",
    #             "000905.SH",
    #             "000852.SH",
    #             "000016.SH",
    #             "399006.SZ",
    #             "000985.SH",
    #             "399101.SZ",
    #             "000688.SH",
    #         ],
    #         "pause_seconds": 0.3,
    #         "fields": ["index_code", "con_code", "trade_date", "weight"],
    #         "primary_key": ["index_code", "con_code", "trade_date"],
    #     },
    #     "adj_factor": {
    #         "data_source": "Akshare",
    #         "data_type": "daily",
    #         "api_name": "adj_factor",
    #         "pause_seconds": 0.2,
    #         "fields": ["ts_code", "trade_date", "adj_factor"],
    #         "primary_key": ["ts_code", "trade_date"],
    #     },
    #     # Akshare 无历史涨跌停接口：由昨收 × 板块涨跌幅推算。
    #     "stk_limit": {
    #         "data_source": "Akshare",
    #         "data_type": "daily",
    #         "api_name": "stk_limit",
    #         "optional": True,
    #         "pause_seconds": 0.2,
    #         "fields": ["ts_code", "trade_date", "up_limit", "down_limit"],
    #         "primary_key": ["ts_code", "trade_date"],
    #     },
    # }

    # 备用 Ricequant / rqdatac（面板切片，URI 见 RQDATAC_URI 或 doc/config.py）---
    # dataset_config 把 data_source 改成 'Ricequant'，并加 'uri': os.getenv('RQDATAC_URI')。
    # 与 Tushare 同一套 api_name。不提供 namechange / 事件表。

    # --- 当前启用：Tushare ---
    if not tushare_token:
        raise RuntimeError("请先设置 TUSHARE_TOKEN 环境变量")
    return {
        'daily': {
            'data_source': 'Tushare',  # 数据源：Tushare
            'data_type': 'daily',      # 数据类型：日频行情
            'api_name': 'daily',       # API接口名：daily
            'token': tushare_token,    # Tushare token
            'fields': ['ts_code', 'trade_date','open', 'high', 'low', 'close', 'pre_close', 'change', 'pct_chg', 'vol', 'amount'],
            'primary_key': ['ts_code', 'trade_date']
        },
        'daily_basic': {
            'data_source': 'Tushare',  # 数据源：Tushare
            'data_type': 'daily',      # 数据类型：日频数据
            'api_name': 'daily_basic', # API接口名：daily_basic
            'token': tushare_token,    # Tushare token
            'fields': ['ts_code', 'trade_date', *DAILY_BASIC_BARRA_FIELDS],
            'primary_key': ['ts_code', 'trade_date'],
            'pause_seconds': 0.15,
        },
        'index': {
            'data_source': 'Tushare',
            'data_type': 'index',
            'api_name': 'index_daily',
            'token': tushare_token,
            # 上证 / 深成 / 创业板 / 沪深300 / 中小综指 / A500 / 50 / 科创 / 1000 / 500 / 中证全A
            'index_list': [
                '000001.SH',
                '399001.SZ',
                '399006.SZ',
                '000300.SH',
                '399101.SZ',
                '000510.SH',
                '000016.SH',
                '000688.SH',
                '000852.SH',
                '000905.SH',
                '000985.SH',
            ],
            'fields': [
                'ts_code', 'trade_date',
                'open', 'high', 'low', 'close',
                'pre_close', 'change', 'pct_chg', 'vol', 'amount',
            ],
            'primary_key': ['ts_code', 'trade_date'],
        },
        # 场内基金名单（ETF / LOF），与 stock_basic 隔离
        'etf_basic': {
            'data_source': 'Tushare',
            'data_type': 'etf_info',
            'api_name': 'fund_basic',
            'token': tushare_token,
            'market': 'E',
            'status': ['L', 'D'],
            'extra_ts_codes': list(ETF_EXTRA_TS_CODES),
            'fields': list(ETF_TUSHARE_BASIC_FIELDS),
            'primary_key': ['ts_code'],
        },
        # 场内基金日线，写入 etf_data，不进 market_data
        'etf_daily': {
            'data_source': 'Tushare',
            'data_type': 'etf',
            'api_name': 'fund_daily',
            'token': tushare_token,
            'pause_seconds': 0.12,
            'fields': list(ETF_TUSHARE_DAILY_FIELDS),
            'primary_key': ['ts_code', 'trade_date'],
        },
        # 申万行业分类：https://tushare.pro/document/2?doc_id=181
        'sw_industry_classify': {
            'data_source': 'Tushare',
            'data_type': 'industry',
            'api_name': 'index_classify',
            'token': tushare_token,
            'src': 'SW2021',
            'levels': ['L1', 'L2', 'L3'],
            'fields': [
                'index_code', 'industry_name', 'parent_code',
                'level', 'industry_code', 'is_pub', 'src',
            ],
            'primary_key': ['src', 'index_code'],
        },
        # 申万行业成分：https://tushare.pro/document/2?doc_id=335
        # is_new 缺省时源会显式拉 Y+N（Tushare 默认 Y，不传拿不到调出历史）。
        # 写入时按 src 整表替换，无需手删库。
        'sw_industry_member': {
            'data_source': 'Tushare',
            'data_type': 'industry',
            'api_name': 'index_member_all',
            'token': tushare_token,
            'src': 'SW2021',
            'fields': [
                'l1_code', 'l1_name', 'l2_code', 'l2_name',
                'l3_code', 'l3_name', 'ts_code', 'name',
                'in_date', 'out_date', 'is_new',
            ],
            'primary_key': ['src', 'ts_code', 'l3_code', 'in_date'],
        },
        # 股票基础信息（ST / 上市日 / 退市日）：https://tushare.pro/document/2?doc_id=25
        # 入库主键用 ts_code → 仓库代码（SZ000001），不用 Tushare 六位 symbol 字段
        'stock_basic': {
            'data_source': 'Tushare',
            'data_type': 'stock_info',
            'api_name': 'stock_basic',
            'token': tushare_token,
            'list_status': ['L', 'D', 'P'],
            'fields': [
                'ts_code', 'symbol', 'name', 'area',
                'industry', 'market', 'list_date', 'delist_date', 'list_status',
            ],
            'primary_key': ['ts_code'],
        },
        # 历史名称变更：https://tushare.pro/document/2?doc_id=100
        # 用于按 asof 判断当时是否 ST，而不是拿今天的名字回溯历史。
        'namechange': {
            'data_source': 'Tushare',
            'data_type': 'stock_info',
            'api_name': 'namechange',
            'token': tushare_token,
            'fields': [
                'ts_code', 'name', 'start_date', 'end_date',
                'ann_date', 'change_reason',
            ],
            'primary_key': ['ts_code', 'start_date', 'name'],
        },
        # 财务指标（按季）：风格 + 质量/基础/成长/每股；PIT 用 ann_date
        'fina_indicator': {
            'data_source': 'Tushare',
            'data_type': 'financial',
            'api_name': 'fina_indicator_vip',
            'token': tushare_token,
            'use_vip': True,
            'pause_seconds': 1.0,
            'fields': list(FINANCIAL_TUSHARE_FIELDS),
            # 同报告期可并存首发/更正两行（update_flag 区分），禁止 keep=last 覆盖
            'primary_key': ['ts_code', 'end_date', 'ann_date', 'update_flag'],
        },
        # 三大报表整表。不传 fields，Tushare 返回全部列。
        # https://tushare.pro/document/2?doc_id=33
        # https://tushare.pro/document/2?doc_id=36
        # https://tushare.pro/document/2?doc_id=44
        'income': {
            'data_source': 'Tushare',
            'data_type': 'financial',
            'api_name': 'income_vip',
            'token': tushare_token,
            'use_vip': True,
            'pause_seconds': 1.0,
            'primary_key': ['ts_code', 'end_date', 'ann_date', 'report_type', 'update_flag'],
        },
        'balancesheet': {
            'data_source': 'Tushare',
            'data_type': 'financial',
            'api_name': 'balancesheet_vip',
            'token': tushare_token,
            'use_vip': True,
            'pause_seconds': 1.0,
            'primary_key': ['ts_code', 'end_date', 'ann_date', 'report_type', 'update_flag'],
        },
        'cashflow': {
            'data_source': 'Tushare',
            'data_type': 'financial',
            'api_name': 'cashflow_vip',
            'token': tushare_token,
            'use_vip': True,
            'pause_seconds': 1.0,
            'primary_key': ['ts_code', 'end_date', 'ann_date', 'report_type', 'update_flag'],
        },
        # 业绩预告 / 快报 / 股东增减持 / 分红送股。事件表，不进 market_data。
        **{
            name: {**cfg, "token": tushare_token}
            for name, cfg in event_dataset_configs().items()
        },
        # 股票池指数成分（asof，禁止用最新快照回溯）
        'universe_index_weight': {
            'data_source': 'Tushare',
            'data_type': 'index_constituent',
            'api_name': 'index_weight',
            'token': tushare_token,
            'index_list': [
                '000300.SH',
                '000905.SH',
                '000852.SH',
                '000016.SH',
                '399006.SZ',
                '000985.SH',  # 请求 000985.CSI，入库仍用此代码（对 zzhz）
                '399101.SZ',
                '000688.SH',
            ],
            'pause_seconds': 0.2,
            'fields': ['index_code', 'con_code', 'trade_date', 'weight'],
            'primary_key': ['index_code', 'con_code', 'trade_date'],
        },
        # 复权因子（写入 market_data）：后复权价 = 原始价 × adj_factor
        # 历史值不随后续分红变化，因此增量入库与 Bin 因子轴都安全。
        'adj_factor': {
            'data_source': 'Tushare',
            'data_type': 'daily',
            'api_name': 'adj_factor',
            'token': tushare_token,
            'pause_seconds': 0.12,
            'fields': ['ts_code', 'trade_date', 'adj_factor'],
            'primary_key': ['ts_code', 'trade_date'],
        },
        # 涨跌停价（写入 market_data）。Tushare 早期交易日经常无此表，空则跳过，不挡日线。
        'stk_limit': {
            'data_source': 'Tushare',
            'data_type': 'daily',
            'api_name': 'stk_limit',
            'token': tushare_token,
            'optional': True,
            'fields': ['ts_code', 'trade_date', 'up_limit', 'down_limit'],
            'primary_key': ['ts_code', 'trade_date'],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="行情调度 + 因子更新")
    parser.add_argument(
        "--start",
        default=os.getenv("YG_QUANT_START_DATE") or None,
        help="可选起点 YYYYMMDD；空库默认仍为 20050101",
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume-initial", action="store_true",
                        help="首次接管旧版未生成配置快照的初始化，保留已写入的日线")
    recovery.add_argument("--repair-limits", action="store_true",
                        help="仅从旧版后缀列修复官方涨跌停价格，不联网或更新因子")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    db_path = str(default_db_path())

    if args.repair_limits:
        if not Path(db_path).is_file():
            parser.error("找不到待修复的数据库")
        count = SQLiteStorage(db_path).repair_official_limits()
        logging.info("已修复 %d 行旧版涨跌停价格", count)
        return
    tushare_token = os.getenv("TUSHARE_TOKEN", "").strip()

    end_date = os.getenv("YG_QUANT_END_DATE") or datetime.now().strftime("%Y%m%d")
    dataset_config = build_dataset_config(tushare_token)
    logger = logging.getLogger("main_scheduler")
    scheduler = UnifiedScheduler(db_path=db_path)

    if args.resume_initial:
        scheduler.resume_initialization(dataset_config, args.start)
    result = scheduler.execute_schedule(
        dataset_config=dataset_config,
        end_date=end_date,
        tushare_token=tushare_token,
        start_date=args.start,
    )
    # 行情残缺时继续更新因子，会得到「看起来成功」但底层不完整的因子序列。
    if not result.get("success"):
        for line in result.get("execution_log") or []:
            logger.error("调度日志: %s", line)
        logger.error("行情调度失败，跳过因子更新: %s", result.get("error_message"))
        sys.exit(1)

    # 因子读取的是投影。新交易日只在 SQLite 里时，strict 读取会直接拒绝。
    logger.info("行情已入库，发布股票行情投影")
    writer = MarketProjectionWriter(
        SQLiteStorage(db_path), str(default_market_projection_dir())
    )
    manifest = writer.publish()
    writer.validate()
    logger.info(
        "行情投影已发布 epoch=%s commit=%s days=%s fields=%s",
        manifest.get("epoch"),
        manifest.get("commit"),
        manifest.get("n_days"),
        len(manifest.get("fields") or ()),
    )

    # 行情更新完成后：清理已删除的因子类对应数据，再增量/全量更新因子。
    # 首次全量默认写满库内可用历史；若只想从某日起算可设 YG_QUANT_FACTOR_START_DATE。
    factor_updater = FactorUpdater(
        db_path=db_path,
        max_workers=int(os.getenv("YG_QUANT_FACTOR_WORKERS", "8")),
    )
    factor_results = factor_updater.update_factors()
    logger.info("因子更新完成: %s 个任务", len(factor_results))
    if not factor_results:
        logger.error("因子阶段 0 个任务，视为失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
