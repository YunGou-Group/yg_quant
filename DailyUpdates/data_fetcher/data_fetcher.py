#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按配置发现数据源并拉取原始表。不做标准化或跨表合并。"""

from functools import lru_cache
from typing import Dict, Optional, Type
import logging
import time
import importlib
import inspect
from pathlib import Path

import pandas as pd

from DailyUpdates.data_fetcher.data_source_base import DataSourceBase

logger = logging.getLogger(__name__)


class MarketDayUnavailable(RuntimeError):
    """可重试的数据集在指定交易日仍然不可用。"""


def _fetch_session(fetch, name, config, day):
    """对已确认的开市日按数据集重试。空表和网络异常共用 61 次机会。"""
    from .data_sources.tushare_data_source import _is_non_retryable_tushare_error

    historical = pd.Timestamp(day).date() < pd.Timestamp.today().date()
    cfg = dict(config, _single_attempt=True)
    for attempt in range(1, 62):
        try:
            frame = fetch(cfg, day, day)
        except Exception as exc:
            if (isinstance(exc, (ValueError, TypeError, KeyError))
                    or _is_non_retryable_tushare_error(exc) or "截断" in str(exc)):
                raise
            reason = type(exc).__name__
            if attempt == 61:
                raise MarketDayUnavailable(f"{day} {name} 61 次请求仍失败，{reason}") from exc
        else:
            if frame is None or frame.empty:
                if config.get("optional") or not historical:
                    return pd.DataFrame()
                reason = "历史空表"
            else:
                if not {"trade_date", "ts_code"}.issubset(frame.columns):
                    raise ValueError(f"{day} {name} 缺少主键字段")
                dates = frame["trade_date"].astype(str).str.replace("-", "", regex=False).str[:8]
                codes = frame["ts_code"]
                if not dates.eq(str(day).replace("-", "")).all():
                    reason = "返回了其他日期"
                elif codes.isna().any() or codes.astype(str).str.strip().eq("").any() or codes.duplicated().any():
                    reason = "股票代码缺失或重复"
                elif name == "daily" and "close" in config.get("fields", ()) and (
                    "close" not in frame or not pd.to_numeric(frame.close, errors="coerce").gt(0).any()
                ):
                    reason = "无有效收盘价"
                else:
                    return frame
        if attempt in (1, 10, 30, 60):
            logger.warning("%s %s %s，第 %d/61 次请求失败", day, name, reason, attempt)
        if attempt < 61:
            time.sleep(1)
    raise MarketDayUnavailable(f"{day} {name} 61 次请求仍失败，{reason}")


_SIDECAR_TYPES = {
    "industry",
    "stock_info",
    "financial",
    "index_constituent",
    "etf",
    "etf_info",
    "event",
}


def daily_bars_unready(dataset_config: Dict, empty_required: list) -> bool:
    """配置了必填 daily 且拉空：盘中/收盘后未落库。复权、涨跌停可能先到，不能当完整行情写。"""
    daily_cfg = dataset_config.get("daily")
    if not daily_cfg or daily_cfg.get("optional"):
        return False
    return "daily" in empty_required


@lru_cache(maxsize=1)
def discover_data_source_classes() -> Dict[str, Type[DataSourceBase]]:
    """扫描 data_sources 目录，键为类名去掉 DataSource 后缀。"""
    data_source_classes: Dict[str, Type[DataSourceBase]] = {}
    data_sources_dir = Path(__file__).parent / "data_sources"
    try:
        for py_file in data_sources_dir.glob("*.py"):
            if py_file.name.startswith("__"):
                continue
            module_name = f"DailyUpdates.data_fetcher.data_sources.{py_file.stem}"
            try:
                module = importlib.import_module(module_name)
                for name, obj in inspect.getmembers(module):
                    if (
                        inspect.isclass(obj)
                        and issubclass(obj, DataSourceBase)
                        and obj is not DataSourceBase
                    ):
                        class_name = name
                        if class_name.endswith("DataSource"):
                            class_name = class_name[:-10]
                        data_source_classes[class_name] = obj
                        print(f"发现数据源类: {name} -> {class_name}")
            except Exception as e:
                print(f"导入模块 {module_name} 失败: {e}")
                continue
        print(f"总共发现 {len(data_source_classes)} 个数据源类")
        return data_source_classes
    except Exception as e:
        print(f"扫描数据源目录失败: {e}")
        return {}


def source_class_for_config(
    config: Dict, classes: Optional[Dict[str, Type[DataSourceBase]]] = None
) -> Optional[Type[DataSourceBase]]:
    name = str(config.get("data_source") or "Tushare")
    registry = classes if classes is not None else discover_data_source_classes()
    return registry.get(name)


def market_uses_range_window(
    configs, classes: Optional[Dict[str, Type[DataSourceBase]]] = None
) -> bool:
    """全部行情源都声明按区间拉取时，引擎走一次 start/end，而不是按自然日循环。"""
    registry = classes if classes is not None else discover_data_source_classes()
    resolved = []
    for config in configs:
        cls = source_class_for_config(config, registry)
        if cls is None:
            return False
        resolved.append(cls)
    return bool(resolved) and all(cls.uses_range_window() for cls in resolved)


class DataFetcher:
    """发现数据源并按配置拉取原始 DataFrame。交易日由调用方用 trade_cal 排队。"""

    def __init__(self, tushare_pro=None, storage=None):
        self.data_sources = {}
        self.pro = tushare_pro
        self.storage = storage
        self.data_source_classes = discover_data_source_classes()
        print("DataFetcher 初始化完成")
        print(f"发现的数据源类: {list(self.data_source_classes.keys())}")

    def register_data_source(self, name: str, data_source_instance):
        self.data_sources[name] = data_source_instance
        print(f"注册数据源: {name}")

    def fetch_dataset(
        self, config: Dict, start_date: str = "", end_date: str = ""
    ) -> pd.DataFrame:
        """按单条数据集配置拉取原始数据（含行业维表）。"""
        return self._create_data_source_and_fetch(config, start_date, end_date)

    def fetch_market_datasets(
        self, dataset_config: Dict, start_date: str, end_date: str, *, expected_session=False
    ) -> Dict[str, pd.DataFrame]:
        """仅在按交易所日历调度单个交易日时重试空表，避免回填区间中的节假日。"""
        dataset_dfs: Dict[str, pd.DataFrame] = {}
        empty_required = []
        for dataset_name, config in dataset_config.items():
            if config.get("data_type") in _SIDECAR_TYPES:
                print(f"跳过 sidecar 数据集（非行情路径）: {dataset_name}")
                continue
            logger.debug(f"拉取数据集: {dataset_name}")
            try:
                if expected_session and config.get("data_source", "Tushare") == "Tushare":
                    df = _fetch_session(self._create_data_source_and_fetch, dataset_name, config, start_date)
                    if df.empty and not config.get("optional"):
                        return {}
                else:
                    df = self._create_data_source_and_fetch(config, start_date, end_date)
            except MarketDayUnavailable:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"数据集 {dataset_name} 在 {start_date} ~ {end_date} 拉取失败: {exc}"
                ) from exc
            if df is None or df.empty:
                if config.get("optional"):
                    logger.debug(f"可选数据集 {dataset_name} 在 {start_date} ~ {end_date} 没有数据，跳过")
                    continue
                print(f"数据集 {dataset_name} 在日期范围 {start_date} 到 {end_date} 没有数据")
                empty_required.append(dataset_name)
                continue
            dataset_dfs[dataset_name] = df
            logger.debug(f"数据集 {dataset_name} 获取到 {len(df)} 条记录")

        if empty_required:
            if daily_bars_unready(dataset_config, empty_required):
                extras = [n for n in dataset_dfs if n != "daily"]
                print(
                    f"{start_date} 日线未就绪，不写入残缺行情"
                    + (f"（已忽略先到的 {extras}）" if extras else "")
                )
                return {}
            raise RuntimeError(
                f"{start_date} ~ {end_date} 以下数据集为空，拒绝写入残缺行情: "
                f"{empty_required}（确认为非交易日或数据源确实无数据时，"
                f"可在配置里给该数据集加 'optional': True）"
            )
        if not dataset_dfs:
            print(f"日期范围 {start_date} 到 {end_date} 所有数据集都没有数据")
        return dataset_dfs

    def _create_data_source_and_fetch(
        self, config: Dict, start_date: str, end_date: str
    ) -> pd.DataFrame:
        data_source_type = config.get("data_source", "Tushare")
        if data_source_type not in self.data_source_classes:
            print(f"不支持的数据源类型: {data_source_type}")
            print(f"可用的数据源类型: {list(self.data_source_classes.keys())}")
            return pd.DataFrame()
        data_source_class = self.data_source_classes[data_source_type]
        data_source = data_source_class()
        return data_source.fetch_data(config, start_date, end_date)
