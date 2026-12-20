#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照上次保存的 dataset_config：新增 install、删减清理、最后统一增量更新。"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from DailyUpdates.data_fetcher.dataset_installer import (
    always_full_sidecar,
    is_industry_dataset,
    is_sidecar_dataset,
)
from DailyUpdates.data_fetcher.data_fetcher import discover_data_source_classes
from DailyUpdates.data_fetcher.stock_data_updater import StockDataUpdater
from DailyUpdates.storage import SQLiteStorage
from DailyUpdates.storage.financial_schema import statement_table_for_api
from yg_quant_repo import default_db_path

logger = logging.getLogger(__name__)


def _business_fields(config: Dict) -> Set[str]:
    return set(config.get("fields", [])) - {
        "ts_code",
        "trade_date",
        "symbol",
        "date",
        "index_code",
        "con_code",
        "l1_code",
        "l2_code",
        "l3_code",
        "in_date",
        "out_date",
        "ann_date",
        "end_date",
    }


def _sanitize_config(dataset_config: Dict) -> Dict:
    """落盘时去掉 token，避免把密钥写进配置快照。"""
    cleaned = {}
    for name, original in dataset_config.items():
        item = {
            key: value
            for key, value in original.items()
            if key.lower() != "token"
        }
        cleaned[name] = item
    return cleaned


def _index_symbol(ts_code: str) -> str:
    text = str(ts_code).strip().upper()
    if "." in text:
        code, market = text.split(".", 1)
        return f"index_{market}{code}"
    if text.startswith("INDEX_"):
        return text
    return f"index_{text}"


def _sidecar_snapshot(config: Dict) -> Dict:
    """sidecar 数据集用于快照对比的关键配置键。"""
    keys = (
        "data_source",
        "data_type",
        "api_name",
        "src",
        "levels",
        "is_new",
        "list_status",
        "use_vip",
        "periods",
        "index_list",
        "optional_index_codes",
        "etf_list",
        "extra_ts_codes",
        "market",
        "status",
        "fields",
        "primary_key",
        "pause_seconds",
        "market",
        "status",
        "extra_ts_codes",
        "etf_list",
    )
    return {key: config.get(key) for key in keys if key in config}


def _added_market_index_codes(old_config: Dict, new_config: Dict) -> List[str]:
    """行情指数数据集（写入 market_data）新增的 ts_code。成分表走 sidecar 快照。"""
    if str(new_config.get("data_type") or "") != "index":
        return []
    previous = {str(code) for code in (old_config.get("index_list") or [])}
    return [
        str(code)
        for code in (new_config.get("index_list") or [])
        if str(code) not in previous
    ]


def _missing_market_index_codes(storage, config: Dict) -> List[str]:
    """配置里有、行情表还没有的指数。名单没变但上次拉空时，也要全量回填。"""
    if str(config.get("data_type") or "") != "index":
        return []
    present = set(storage.list_index_symbols())
    return [
        str(code)
        for code in (config.get("index_list") or [])
        if _index_symbol(code) not in present
    ]


def _atomic_json(path: Path, data: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _config_digest(config: Dict) -> str:
    clean = json.dumps(_sanitize_config(config), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


class UnifiedScheduler:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or default_db_path()).expanduser().resolve()
        self.storage = SQLiteStorage(str(self.db_path))
        self.config_snapshot_path = self.db_path.parent / "dataset_config.json"
        self.pending_path = self.db_path.with_suffix(self.db_path.suffix + ".initial.json")

    def resume_initialization(self, config: Dict, start: Optional[str] = None) -> None:
        """一次性接管旧版中途失败的空库。仅在确认过字段和指数名单后显式调用。"""
        if self.config_snapshot_path.exists() or self.storage.get_registry():
            raise ValueError("已有正式配置，不能按首次初始化接管")
        if self.pending_path.exists():
            return
        earliest, _ = self.storage.get_calendar_range()
        if not earliest or not self.storage.get_latest_market_date():
            raise ValueError("没有可续传的行情")
        fields = set(self.storage.get_market_fields())
        for name, cfg in config.items():
            if is_sidecar_dataset(cfg):
                continue
            if _business_fields(cfg) - fields or _missing_market_index_codes(self.storage, cfg):
                raise ValueError(f"已有行情与 {name} 字段或指数名单不匹配，拒绝接管")
        _atomic_json(self.pending_path, {
            "config": _config_digest(config), "start": start or earliest, "completed": {},
        })

    def _initial_progress(self, config: Dict, start: str) -> Dict:
        digest = _config_digest(config)
        if self.pending_path.is_file():
            state = json.loads(self.pending_path.read_text(encoding="utf-8"))
            if state["config"] != digest:
                raise ValueError("初始化配置发生变化，请先用原配置完成续传")
            return state
        state = {"config": digest, "start": start, "completed": {}}
        _atomic_json(self.pending_path, state)
        return state

    def _load_previous_config(self) -> Dict:
        if not self.config_snapshot_path.exists():
            return {}
        try:
            with open(self.config_snapshot_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning(f"读取配置快照失败，将视为首次配置: {exc}")
            return {}

    def _save_config_snapshot(self, dataset_config: Dict) -> None:
        payload = _sanitize_config(dataset_config)
        self.config_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.config_snapshot_path, payload)
        logger.info(f"已保存配置快照: {self.config_snapshot_path}")

    def analyze_config(self, dataset_config: Dict) -> Dict:
        """对照上次保存的 dataset_config，拆分新增 / 删减 / 增量更新。"""
        previous = self._load_previous_config()
        full_rebuild = self.storage.get_latest_market_date() is None or (
            hasattr(self, "pending_path") and self.pending_path.is_file()
        )

        install_dataset_config: Dict = {}
        remove_datasets: Dict = {}
        remove_fields: Dict[str, List[str]] = {}

        if full_rebuild:
            # 空库：行情走统一重建；sidecar 维表单独 install。
            sidecar_install = {
                name: config.copy()
                for name, config in dataset_config.items()
                if is_sidecar_dataset(config)
            }
            return {
                "full_rebuild": True,
                "install_dataset_config": sidecar_install,
                "remove_datasets": {},
                "remove_fields": {},
                "update_dataset_config": dataset_config,
                "summary": {
                    "total_datasets": len(dataset_config),
                    "new_datasets": len(sidecar_install),
                    "removed_datasets": 0,
                    "new_fields": 0,
                    "removed_fields": 0,
                },
            }

        # 新增数据集 / 新增字段 / 行情指数名单扩容 → install
        for name, config in dataset_config.items():
            if name not in previous:
                install_dataset_config[name] = config.copy()
                continue

            if is_sidecar_dataset(config):
                if _sidecar_snapshot(config) != _sidecar_snapshot(previous[name]):
                    install_dataset_config[name] = config.copy()
                continue

            current_fields = _business_fields(config)
            old_fields = _business_fields(previous[name])
            new_fields = current_fields - old_fields
            added_indexes = list(
                dict.fromkeys(
                    _added_market_index_codes(previous[name], config)
                    + _missing_market_index_codes(self.storage, config)
                )
            )
            if not new_fields and not added_indexes:
                continue

            install_config = config.copy()
            if new_fields and not added_indexes:
                install_config["fields"] = sorted(
                    new_fields | {"ts_code", "trade_date"}
                )
            elif added_indexes and not new_fields:
                install_config["index_list"] = added_indexes
            install_dataset_config[name] = install_config

        # 删减数据集 / 删减字段
        for name, old_config in previous.items():
            if name not in dataset_config:
                remove_datasets[name] = old_config
                continue
            if is_sidecar_dataset(old_config) or is_sidecar_dataset(
                dataset_config[name]
            ):
                continue
            old_fields = _business_fields(old_config)
            current_fields = _business_fields(dataset_config[name])
            deleted = sorted(old_fields - current_fields)
            if deleted:
                remove_fields[name] = deleted

        return {
            "full_rebuild": False,
            "install_dataset_config": install_dataset_config,
            "remove_datasets": remove_datasets,
            "remove_fields": remove_fields,
            "update_dataset_config": dataset_config,
            "summary": {
                "total_datasets": len(dataset_config),
                "new_datasets": sum(
                    1 for name in install_dataset_config if name not in previous
                ),
                "removed_datasets": len(remove_datasets),
                "new_fields": sum(
                    0
                    if is_sidecar_dataset(cfg)
                    else (
                        len(_business_fields(cfg))
                        if name not in previous
                        else len(
                            _business_fields(cfg)
                            - _business_fields(previous[name])
                        )
                    )
                    for name, cfg in install_dataset_config.items()
                ),
                "removed_fields": sum(len(v) for v in remove_fields.values()),
            },
        }

    @staticmethod
    def _with_token(configs: Dict, token: str) -> Dict:
        classes = discover_data_source_classes()
        result = {}
        for name, original in configs.items():
            config = original.copy()
            src_name = str(config.get("data_source") or "Tushare")
            cls = classes.get(src_name)
            if token and cls is not None and getattr(cls, "requires_token", False):
                config.setdefault("token", token)
            result[name] = config
        return result

    def _delete_removed(
        self,
        remove_datasets: Dict,
        remove_fields: Dict[str, List[str]],
        current_config: Dict,
    ) -> List[str]:
        logs: List[str] = []

        for name, old_config in remove_datasets.items():
            data_type = old_config.get("data_type")
            api_name = old_config.get("api_name")
            if is_industry_dataset(old_config):
                src = old_config.get("src", "SW2021")
                self.storage.clear_industry_data(src=src, api_name=api_name)
                logs.append(
                    f"已删除行业数据集 {name} 数据 (src={src}, api={api_name})"
                )
            elif data_type == "stock_info" and api_name == "stock_basic":
                self.storage.clear_stock_basic()
                logs.append(f"已清空 stock_basic ({name})")
            elif data_type == "stock_info" and api_name == "namechange":
                self.storage.clear_stock_namechange()
                logs.append(f"已清空 stock_namechange ({name})")
            elif data_type == "financial":
                table = statement_table_for_api(api_name)
                if table:
                    self.storage.clear_financial_statement(table)
                    logs.append(f"已清空 {table} ({name})")
                else:
                    self.storage.clear_financial_indicator()
                    logs.append(f"已清空 financial_indicator ({name})")
            elif data_type == "event":
                self.storage.clear_event(api_name)
                logs.append(f"已清空 {api_name} ({name})")
            elif data_type == "index_constituent":
                self.storage.clear_index_constituents(
                    old_config.get("index_list")
                )
                logs.append(f"已删除指数成分数据集 {name}")
            elif data_type == "etf" and api_name == "fund_daily":
                self.storage.clear_etf_data()
                logs.append(f"已清空 etf_data ({name})")
            elif data_type == "etf_info":
                self.storage.clear_etf_basic()
                logs.append(f"已清空 etf_basic ({name})")
            elif data_type == "index" or old_config.get("index_list"):
                # 行情指数行；勿误删 index_constituent 配置
                if data_type == "index":
                    symbols = [
                        _index_symbol(code)
                        for code in old_config.get("index_list", [])
                    ]
                    deleted = self.storage.delete_symbols(symbols)
                    logs.append(
                        f"已删除数据集 {name} 对应指数行情行: {deleted} 个标的"
                    )
            self.storage.unregister_dataset(name)
            logs.append(f"已从注册表移除数据集 {name}")

        still_used: Set[str] = set()
        for config in current_config.values():
            if is_sidecar_dataset(config):
                continue
            still_used |= _business_fields(config)

        unused_fields: Set[str] = set()
        for name, fields in remove_fields.items():
            cfg = current_config.get(name, {})
            if is_sidecar_dataset(cfg):
                continue
            unused_fields |= set(fields)
        unused_fields -= still_used

        if unused_fields:
            dropped = self.storage.drop_market_fields(unused_fields)
            if dropped:
                logs.append(f"已删除不再使用的字段列: {dropped}")

        return logs

    def execute_schedule(
        self,
        dataset_config: Dict,
        end_date: Optional[str] = None,
        tushare_token: Optional[str] = None,
        start_date: Optional[str] = None,
    ) -> Dict:
        end_date = end_date or datetime.now().strftime("%Y%m%d")
        token = tushare_token or ""
        analysis = self.analyze_config(dataset_config)
        result = {
            "analysis": analysis,
            "execution_log": [],
            "update_results": {},
            "install_results": {},
            "delete_results": {},
            "success": True,
            "error_message": None,
        }

        try:
            installs = self._with_token(
                analysis["install_dataset_config"], token
            )
            full_rebuild = bool(analysis.get("full_rebuild"))
            # 与 StockDataUpdater.first_date_str 对齐；空库 sidecar 不得依赖空日历。
            schedule_start = (
                "".join(ch for ch in str(start_date) if ch.isdigit())[:8]
                if start_date
                else "20050101"
            )

            progress = None
            if full_rebuild:
                progress = self._initial_progress(dataset_config, schedule_start)
                schedule_start = str(progress["start"]).replace("-", "")
                if start_date and str(start_date).replace("-", "") != schedule_start:
                    raise ValueError(f"续传起点已固定为 {schedule_start}，请省略 --start")

            def _install_datasets(start_date=None, end_date_arg=None):
                if not installs:
                    return
                result["execution_log"].append(
                    f"开始 INSTALL，新增数据集/字段: {list(installs.keys())}"
                )
                installer = StockDataUpdater(
                    str(self.db_path), token, dataset_config=installs
                )
                failed = []
                for name, config in installs.items():
                    last = progress["completed"].get(name) if progress else None
                    if last and last >= end_date_arg:
                        result["execution_log"].append(f"续传跳过已完成数据集 {name}")
                        continue
                    if last:
                        ok = installer.dataset_installer.update_sidecar_dataset(
                            name, config, end_date=end_date_arg
                        )
                    else:
                        ok = installer.install_new_dataset(
                            name, config, start_date=start_date, end_date=end_date_arg
                        )
                    if not ok:
                        failed.append(name)
                    elif progress is not None:
                        progress["completed"][name] = end_date_arg
                        _atomic_json(self.pending_path, progress)
                if failed:
                    raise RuntimeError(f"以下数据集历史回填失败: {failed}")
                result["install_results"]["global_install"] = {
                    "status": "success",
                    "datasets": list(installs.keys()),
                }
                result["execution_log"].append("新增配置历史回填完成")

            if full_rebuild:
                # 空库：先建行情日历，再装 sidecar（显式传入本次调度区间）。
                market_updates = self._with_token(
                    {
                        name: config
                        for name, config in dataset_config.items()
                        if not is_sidecar_dataset(config)
                    },
                    token,
                )
                result["execution_log"].append(
                    f"初始化或续传行情，数据集: {list(market_updates.keys())}"
                )
                updater = StockDataUpdater(
                    str(self.db_path), token, dataset_config=market_updates
                )
                if not updater.update_all(end_date, start_date=schedule_start):
                    raise RuntimeError("初始化行情 UPDATE 失败，已保留进度，下次自动补缺")

                result["update_results"]["global_update"] = {"status": "success"}
                result["execution_log"].append("初始化行情检查及补缺完成")
                _install_datasets(schedule_start, end_date)
            else:
                # 新字段回填也要把上界接到本次调度日，避免扫到前瞻日历。
                _install_datasets(None, end_date)

            if installs and not full_rebuild:
                # INSTALL 已经把维表写入 SQLite；注册表必须马上跟上，
                # 否则后面 UPDATE 失败会让下一轮把同一数据集再全量拉一遍。
                self._save_config_snapshot(dataset_config)
                self.storage.replace_registry(_sanitize_config(dataset_config))
                result["execution_log"].append("INSTALL 后已写入配置快照")

            delete_logs = self._delete_removed(
                analysis["remove_datasets"],
                analysis["remove_fields"],
                dataset_config,
            )
            if delete_logs:
                result["delete_results"]["logs"] = delete_logs
                result["execution_log"].extend(delete_logs)

            if not full_rebuild:
                updates = self._with_token(dataset_config, token)
                # 本轮刚 INSTALL 过的 always-full sidecar（如行业成分）无需再全量拉一次
                for name in list(installs):
                    cfg = updates.get(name)
                    if cfg is not None and (
                        always_full_sidecar(cfg)
                        or cfg.get("data_type") == "index_constituent"
                    ):
                        updates.pop(name)
                        result["execution_log"].append(
                            f"跳过 UPDATE {name}（本轮 INSTALL 已写入）"
                        )
                result["execution_log"].append(
                    f"开始 UPDATE，数据集: {list(updates.keys())}"
                )
                updater = StockDataUpdater(
                    str(self.db_path), token, dataset_config=updates
                )
                if not updater.update_all(end_date, start_date=start_date):
                    raise RuntimeError("增量 UPDATE 失败")
                result["update_results"]["global_update"] = {"status": "success"}
                result["execution_log"].append("增量更新完成")

            self._save_config_snapshot(dataset_config)
            self.storage.replace_registry(_sanitize_config(dataset_config))
            active_srcs = {
                config.get("src", "SW2021")
                for config in dataset_config.values()
                if is_industry_dataset(config)
            }
            self.storage.prune_industry_sources(active_srcs)
            active_index_codes = set()
            for config in dataset_config.values():
                if config.get("data_type") == "index_constituent":
                    active_index_codes.update(config.get("index_list") or [])
            self.storage.prune_index_constituents(active_index_codes)
            if progress is not None:
                self.pending_path.unlink(missing_ok=True)
            result["execution_log"].append("配置快照与注册表已更新")

        except Exception as exc:
            result["success"] = False
            result["error_message"] = str(exc)
            result["execution_log"].append(f"执行失败: {exc}")
            logger.error(f"调度执行失败: {exc}")
        return result

    def get_registry_info(self) -> Dict:
        datasets = self.storage.get_registry()
        return {"total_datasets": len(datasets), "datasets": datasets}

    def clear_registry(self):
        self.storage.clear_registry()
        if self.config_snapshot_path.exists():
            self.config_snapshot_path.unlink()
