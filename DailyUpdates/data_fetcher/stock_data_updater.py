#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch, normalize, and persist daily market data in SQLite."""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Set

for _p in Path(__file__).resolve().parents:
    if (_p / "yg_quant_repo.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break
else:
    raise RuntimeError("找不到 yg_quant 仓库根目录（缺少 yg_quant_repo.py）")
from yg_quant_repo import default_db_path, ensure_repo_root

ensure_repo_root()

import pandas as pd
import tushare as ts
from loguru import logger
from tqdm import tqdm

from DailyUpdates.data_fetcher.data_fetcher import DataFetcher, MarketDayUnavailable, market_uses_range_window
from DailyUpdates.data_fetcher.data_processor import DataProcessor
from DailyUpdates.data_fetcher.preprocessing.market_bars import load_prev_adj
from DailyUpdates.data_fetcher.dataset_installer import DatasetInstaller, is_sidecar_dataset
from DailyUpdates.data_fetcher.trade_calendar import (
    FORWARD_DAYS,
    forward_window,
    refresh_open_calendar,
)
from DailyUpdates.storage import SQLiteStorage


class StockDataUpdater:
    """Main controller for full and incremental market-data updates."""

    def __init__(
        self,
        db_path: str,
        tushare_token: str = "",
        max_workers: int = 4,
        dataset_config: Optional[Dict] = None,
    ):
        self.db_path = Path(db_path).expanduser().resolve()
        self.storage = SQLiteStorage(str(self.db_path))
        self.tushare_token = tushare_token
        self.max_workers = max_workers
        self.first_date_str = "20050101"

        self.pro = None
        if tushare_token:
            self.pro = ts.pro_api(tushare_token)
        self.data_fetcher = DataFetcher(tushare_pro=self.pro, storage=self.storage)
        self.data_processor = DataProcessor()
        self._refresh_limit_context()
        self.dataset_installer = DatasetInstaller(
            self.storage, self.data_fetcher, self.data_processor
        )

        self.dataset_config = dataset_config or {
            "daily": {
                "data_source": "Tushare",
                "data_type": "daily",
                "token": tushare_token,
                "api_name": "daily",
                "fields": [
                    "ts_code",
                    "trade_date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "pre_close",
                    "change",
                    "pct_chg",
                    "vol",
                    "amount",
                ],
                "primary_key": ["ts_code", "trade_date"],
            }
        }
        logger.info(f"更新器初始化完成，SQLite 数据库: {self.db_path}")

    def _refresh_limit_context(self) -> None:
        """给预处理补涨跌停用：PIT 名称（ST）、上市日、交易日历。"""
        namechange = None
        list_dates = None
        calendar = None
        try:
            frame = self.storage.read_stock_namechange()
            if frame is not None and not frame.empty:
                namechange = frame
        except Exception:
            logger.debug("读取 namechange 失败，补涨跌停时不按 ST 处理", exc_info=True)
        try:
            basic = self.storage.read_stock_basic()
            if (
                basic is not None
                and not basic.empty
                and "list_date" in basic.columns
                and "symbol" in basic.columns
            ):
                listed = pd.to_datetime(
                    basic.drop_duplicates("symbol").set_index("symbol")["list_date"],
                    errors="coerce",
                )
                list_dates = listed[listed.notna()]
        except Exception:
            logger.debug("读取 stock_basic 失败，无法识别上市初期不设限", exc_info=True)
        try:
            days = self.storage.list_trade_dates()
            if days:
                calendar = days
        except Exception:
            logger.debug("读取交易日历失败，上市初期按自然日近似", exc_info=True)
        self.data_processor.set_limit_context(namechange, list_dates, calendar)

    def _split_configs(self) -> tuple:
        market = {}
        sidecar = {}
        for name, config in self.dataset_config.items():
            if is_sidecar_dataset(config):
                sidecar[name] = config
            else:
                market[name] = config
        return market, sidecar

    def _get_all_fields(self) -> Set[str]:
        market_config, _ = self._split_configs()
        return {
            field
            for config in market_config.values()
            for field in config.get("fields", [])
            if field not in {"ts_code", "trade_date", "symbol", "date"}
        }

    def update_sidecar_datasets(self, end_date: Optional[str] = None) -> bool:
        """日常 sidecar 更新：有存量增量，空表/行业成分全量。"""
        _, sidecar_config = self._split_configs()
        if not sidecar_config:
            return True
        failed = []
        for name, config in sidecar_config.items():
            logger.info(f"更新 sidecar 数据集: {name}")
            if not self.dataset_installer.update_sidecar_dataset(
                name, config, end_date=end_date
            ):
                failed.append(name)
        if failed:
            raise RuntimeError(f"sidecar 数据集更新失败: {failed}")
        self._refresh_limit_context()
        return True

    def get_current_stock_codes(self) -> Set[str]:
        return self.storage.get_instruments()

    def _get_data_for_date(self, start_date: str, end_date: str) -> pd.DataFrame:
        market_config, _ = self._split_configs()
        if not market_config:
            return pd.DataFrame()
        frames = self.data_fetcher.fetch_market_datasets(
            market_config, start_date, end_date, expected_session=start_date == end_date
        )
        prev_adj = (
            load_prev_adj(self.storage, start_date)
            if _config_has_adj_factor(market_config)
            else None
        )
        data = self.data_processor.build_panel(
            frames,
            market_config,
            start_date,
            self.get_current_stock_codes(),
            self._get_all_fields(),
            prev_adj=prev_adj,
        )
        if data is None or data.empty:
            logger.warning(f"{start_date} 至 {end_date} 没有数据")
            return pd.DataFrame()
        return data

    def install_new_dataset(
        self,
        dataset_name: str,
        dataset_config: Dict,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> bool:
        return self.dataset_installer.install_new_dataset(
            dataset_name,
            dataset_config,
            start_date=start_date,
            end_date=end_date,
        )

    def update_all_stock_by_trade_day(self, trade_date_str: str) -> int:
        result = self._get_data_for_date(trade_date_str, trade_date_str)
        if result.empty:
            return 0

        if "daily" in self.dataset_config and "close" in self.dataset_config["daily"].get("fields", ()):
            stocks = ~result["symbol"].str.startswith("index_")
            active = (int(pd.to_numeric(result.loc[stocks, "close"], errors="coerce").gt(0).sum())
                      if "close" in result else 0)
            if not active:
                raise MarketDayUnavailable(f"{trade_date_str} 清洗后无有效股票日线")
            prior = getattr(self, "_last_session_count", 0)
            if prior and active < prior / 2:
                logger.warning("{} 有效日线从上次写入的 {} 条降至 {} 条，请检查覆盖率", trade_date_str, prior, active)
            self._last_session_count = active
        return self.storage.upsert_market_data(result)

    def _market_uses_range_window(self) -> bool:
        """按数据源类上的 FetchSlice 决定窗口，不按厂商名分支。"""
        market, _ = self._split_configs()
        return market_uses_range_window(
            market.values(), self.data_fetcher.data_source_classes
        )

    def _upsert_range(self, start_date: str, end_date: str) -> int:
        data = self._get_data_for_date(start_date, end_date)
        if data is None or data.empty:
            logger.warning(f"{start_date} 至 {end_date} 没有数据")
            return 0
        written = self.storage.upsert_market_data(data)
        logger.info(f"{start_date} ~ {end_date} 写入 {written} 行")
        del data
        return written

    def _trade_days(self, start: str, end: str) -> list:
        """只枚举交易所交易日。有远端日历时以 trade_cal 为准，不用本地行情日截断。"""
        digits_s = "".join(ch for ch in str(start) if ch.isdigit())[:8]
        digits_e = "".join(ch for ch in str(end) if ch.isdigit())[:8]
        start_iso = f"{digits_s[:4]}-{digits_s[4:6]}-{digits_s[6:8]}"
        end_iso = f"{digits_e[:4]}-{digits_e[4:6]}-{digits_e[6:8]}"
        if self.pro is not None:
            # 按不重叠的区间获取完整开闭市状态，留出接口行数上限余量。
            begin, finish = pd.Timestamp(start_iso), pd.Timestamp(end_iso)
            days = set()
            closed = set()
            while begin <= finish:
                stop = min(finish, begin + pd.DateOffset(years=10) - pd.Timedelta(days=1))
                frame = self.pro.trade_cal(
                    exchange="SSE", start_date=begin.strftime("%Y%m%d"),
                    end_date=stop.strftime("%Y%m%d"),
                )
                if frame is None or (frame.empty and (stop - begin).days >= 14):
                    raise RuntimeError(f"trade_cal 未覆盖 {begin.date()} ~ {stop.date()}")
                if not frame.empty:
                    dates = pd.to_datetime(frame["cal_date"].astype(str), format="%Y%m%d")
                    if not dates.between(begin, stop).all():
                        raise RuntimeError("trade_cal 返回日期超出请求区间")
                    iso = dates.dt.strftime("%Y-%m-%d")
                    if "is_open" in frame:
                        state = pd.to_numeric(frame.is_open, errors="coerce")
                        if not state.isin([0, 1]).all():
                            raise RuntimeError("trade_cal 返回无效开闭市状态")
                        days.update(iso[state.eq(1)])
                        closed.update(iso[state.eq(0)])
                    else:
                        days.update(iso)
                begin = stop + pd.Timedelta(days=1)
            if days & closed:
                raise RuntimeError("trade_cal 开闭市状态冲突")
            if closed:
                self.storage.sync_trade_calendar(sorted(days), sorted(closed))
                return sorted(days)
        else:
            days = [
                str(d)
                for d in self.storage.list_trade_dates(
                    start_date=start_iso, end_date=end_iso
                )
            ]
            if days:
                last = max(str(d).replace("-", "")[:8] for d in days)
                if last < digits_e:
                    raise RuntimeError(
                        f"本地交易日历只到 {last}，覆盖不到 {end_iso}，且没有远端日历"
                    )
            else:
                raise RuntimeError(
                    f"无交易日历覆盖 {start_iso} ~ {end_iso}，拒绝按自然日探测"
                )
        # trade_cal 常按新日期在前返回；升序才能沿 (symbol, trade_date) 追加写入。
        days = sorted(days)
        if days:
            self.storage.upsert_trade_calendar(days)
        return days

    def _missing_trade_days(self, start: str, end: str) -> list:
        """仅查本地行情，交易日历已在本轮更新。"""
        return self.storage.missing_market_dates(
            pd.Timestamp(start).strftime("%Y-%m-%d"), pd.Timestamp(end).strftime("%Y-%m-%d")
        )

    def _write_trade_days(self, days: list) -> bool:
        if not days:
            return True
        start_ymd = str(days[0]).replace("-", "")
        end_ymd = str(days[-1]).replace("-", "")
        today = datetime.date.today().strftime("%Y%m%d")
        if self._market_uses_range_window():
            written = self._upsert_range(start_ymd, end_ymd)
            if written <= 0:
                if all(
                    "".join(ch for ch in str(d) if ch.isdigit())[:8] >= today
                    for d in days
                ):
                    logger.info(
                        "{} ~ {} 日线未就绪，跳过（不视为失败）", start_ymd, end_ymd
                    )
                    return True
                logger.error(
                    "{} ~ {} 有 {} 个交易日但写入 0 行", start_ymd, end_ymd, len(days)
                )
                return False
            return True
        failed = []
        skipped_unready = []
        for trade_date in tqdm(days, desc="行情写入"):
            ymd = str(trade_date).replace("-", "")
            try:
                written = self.update_all_stock_by_trade_day(ymd)
            except MarketDayUnavailable as exc:
                logger.error("{}", exc)
                failed.append(trade_date)
                continue
            if written <= 0:
                if ymd >= today:
                    skipped_unready.append(trade_date)
                    logger.info("{} 日线未就绪，跳过（不视为失败）", ymd)
                else:
                    failed.append(trade_date)
        if skipped_unready:
            logger.info("未就绪交易日已跳过: {}", skipped_unready)
        if failed:
            logger.error("以下交易日写入失败: {}", failed)
            return False
        return True

    def _calendar_config(self) -> Optional[Dict]:
        daily = (self.dataset_config or {}).get("daily")
        if daily:
            return daily
        configs = list((self.dataset_config or {}).values())
        return configs[0] if configs else None

    def refresh_forward_calendar(self, from_date: Optional[str] = None) -> int:
        """把当前数据源已公布的未来开市日写入本地，供实盘取 T+1。"""
        cfg = self._calendar_config()
        if not cfg:
            return 0
        start, end = forward_window(from_date, FORWARD_DAYS)
        return refresh_open_calendar(self.storage, cfg, start, end)

    def rebuild_market_data(self, end_date: Optional[str] = None) -> bool:
        end_date = end_date or datetime.date.today().strftime("%Y%m%d")
        days = self._trade_days(self.first_date_str, end_date)
        if self._market_uses_range_window():
            logger.info("行情源按区间拉取（BY_SYMBOL/BY_PANEL），一次写入整个窗口")
        return self._write_trade_days(days)

    def update_market_data(self, end_date: Optional[str] = None, start_date: Optional[str] = None):
        end_date = end_date or datetime.date.today().strftime("%Y%m%d")
        latest = self.storage.get_latest_market_date()
        cal_start, _ = self.storage.get_calendar_range()
        begin = pd.Timestamp(start_date or (cal_start if latest else None) or self.first_date_str)
        end = pd.Timestamp(end_date)
        if begin > end:
            return True
        if self.pro is None:
            try:
                self.refresh_forward_calendar(from_date=end_date)
            except Exception:
                logger.exception("前瞻交易日历刷新失败")
            calendar_end = end_date
        else:
            # 历史、增量、前瞻走同一轮，空洞查询不再访问网络。
            _, calendar_end = forward_window(end_date, FORWARD_DAYS)
        self._trade_days(begin.strftime("%Y%m%d"), calendar_end)
        start_iso, end_iso = begin.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        self.data_processor.calendar = self.storage.list_trade_dates(end_date=end_iso)
        days = [day for day in self.data_processor.calendar if day >= start_iso]
        if latest:
            holes = self._missing_trade_days(start_iso, min(latest, end_iso))
            if holes:
                logger.warning("本地行情缺交易日，将回填: {}", holes)
            days = sorted(set(holes) | {d for d in days if d > latest})
        if not days:
            logger.info("没有需要写入的交易日，跳过增量")
            return True
        return self._write_trade_days(days)

    def update_all(self, end_date: Optional[str] = None, start_date: Optional[str] = None):
        market_config, sidecar_config = self._split_configs()
        ok = True
        if market_config:
            original = self.dataset_config
            self.dataset_config = market_config
            try:
                ok = bool(self.update_market_data(end_date, start_date=start_date)) and ok
            finally:
                self.dataset_config = original
        if sidecar_config:
            try:
                ok = bool(self.update_sidecar_datasets(end_date)) and ok
            except Exception:
                logger.exception("sidecar 更新失败")
                ok = False
        return ok


def _config_has_adj_factor(dataset_config) -> bool:
    return any(
        "adj_factor" in (config.get("fields") or [])
        for config in dataset_config.values()
    )


def main():
    token = os.getenv("TUSHARE_TOKEN", "")
    updater = StockDataUpdater(
        db_path=str(default_db_path()),
        tushare_token=token,
    )
    updater.update_all()


if __name__ == "__main__":
    main()
