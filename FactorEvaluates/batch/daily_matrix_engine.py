#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""日度矩阵引擎：立方进 SharedMemory 后按日期切段多进程。"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..base_metric import BaseMetric
from ..exposure_engine import RAW_STYLE_NAMES
from ..metrics.extra_ic_metrics import DECAY_HORIZONS
from .shared_panel_store import SharedPanelStore
from .day_worker import evaluate_date_range, init_worker_panel, run_chunk_batch
from .shared_mem import ShmArray, ShmPack
from .resource.estimator import BatchCost
from .resource.dispatch import dispatch
from .resource.monitor import memory
from ..metrics.statistics_metrics import AUTOCORR_LAGS


class DailyMatrixEngine:
    def __init__(
        self,
        store: SharedPanelStore,
        metrics: Sequence[BaseMetric],
        params: Mapping,
        label_metrics: Optional[Sequence[BaseMetric]] = None,
        *,
        need_daily_corr: bool = True,
    ):
        self.store = store
        self.metrics = [m for m in metrics if m.has_matrix()]
        self.label_metrics = [m for m in (label_metrics or []) if m.has_label_history()]
        self.params = dict(params)
        self.need_daily_corr = bool(need_daily_corr)
        self.n_quantiles = int(self.params.get("n_quantiles", 10))
        self.min_obs = int(self.params.get("min_obs", 10))
        self._panel_pack: Optional[ShmPack] = None
        self._style = self._style_stack()
        # Both paths now use the packed style matrix or X_T exclusively.
        self.store.style.clear()
        self.store.open = np.empty((0, 0), dtype=np.float32)
        self._fwd_decay, self._decay_h = self._decay_stack()
        self._pool = None
        self._pool_workers = 0
        self.metric_errors: List[Dict[str, Any]] = []

    def batch_cost(self, keys, read_width):
        days, stocks = self.store.mask.shape
        ranks = any(m.get_name() == "factor_autocorr" for m in self.metrics)
        return BatchCost(days, stocks, keys, read_width, bool(self.label_metrics),
                         max(AUTOCORR_LAGS) if ranks else 0, self.store.source_stocks)

    def prepare(self, planner, workers, width):
        """Account for the existing pool once. Never overlap old and new pools."""
        if self._pool is not None:
            transient = planner.cost.fixed(width) + workers * planner.cost.scratch(width)
            if self._pool_workers == workers and planner.policy.fits(memory(), transient):
                return workers
            self.close_pool()
        workers = min(workers, planner.fresh(memory(), width))
        if workers > 1 and self._panel_pack is None:
            # Copy base arrays one at a time before allocating a batch cube.
            panels = [self.store.mask, *self.store.fwd.values(), self._style, self._fwd_decay,
                      self.store.industry_ids, self.store.x_t, self.store.market_fits]
            peak = max(a.nbytes * (1 if a.flags.c_contiguous else 2)
                       for a in panels if a is not None)
            del panels
            if not planner.policy.fits(memory(), peak):
                return 1
            self._ensure_panel_pack()
            workers = min(workers, planner.fresh(memory(), width))
        return workers

    def run(self, names, loader, acc_corr, acc_corr_n, arrays, name_index, *,
            monitor, planner, progress=None, n_workers=1, batch_i=0, n_batches=1):
        with ShmPack() as pack:
            if n_workers > 1:
                shape = (*self.store.mask.shape, len(names))
                cube = pack.add("cube", ShmArray.create_empty(shape, np.float32, initialize=False))
                loader.fill_cube(names, cube)
            else:
                cube = loader.load_cube(names)
            monitor.sample(force=True)
            workers = planner.after_load(monitor.latest, len(names), n_workers, self._pool is not None)
            if workers == 0:
                self.close_pool()
                workers = planner.after_load(memory(), len(names), n_workers, False)
                if workers == 0:
                    raise MemoryError("加载因子后可用内存不足，请释放内存或减小 --batch-size")
            self._evaluate(names, cube, acc_corr, acc_corr_n, arrays, name_index,
                           monitor, planner, pack, progress, workers, batch_i, n_batches)
            return workers

    def _evaluate(self, names, cube, acc_corr, acc_corr_n, arrays, name_index,
                  monitor, planner, batch_pack, progress, workers, batch_i, n_batches):
        n_dates, n_stocks, n_f = cube.shape
        key_list = [key for key, arr in arrays.items() if arr.ndim == 2 and arr.shape[0] == n_dates]
        key_index = {key: i for i, key in enumerate(key_list)}
        need_labels = bool(self.label_metrics)
        say = progress or (lambda *_a, **_k: None)
        cols = np.array([name_index[name] for name in names], dtype=np.int32)

        def run_local(t0, t1):
            return evaluate_date_range(
                cube=cube,
                mask=self.store.mask,
                fwd=self.store.fwd[int(self.store.horizon)],
                fwd_20=self._fwd_hold(),
                fwd_decay=self._fwd_decay,
                decay_horizons=self._decay_h,
                style=self._style,
                x_t=self.store.x_t,
                industry_ids=self.store.industry_ids,
                market_fits=self.store.market_fits,
                x_names=self.store.x_names,
                out=out,
                labels=labels,
                key_index=key_index,
                metrics=self.metrics,
                params=self.params,
                t0=t0,
                t1=t1,
                min_obs=self.min_obs,
                n_quantiles=self.n_quantiles,
                size_col=self._size_col(),
                need_daily_corr=self.need_daily_corr,
                sample=monitor.sample,
            )

        if workers <= 1:
            out = np.full((len(key_list), n_dates, n_f), np.nan, dtype=np.float32)
            labels = np.zeros((n_dates, n_stocks, n_f), dtype=np.int8) if need_labels else None
            corr_sum, corr_n, errors = run_local(0, n_dates)
            self._record_errors(errors)
            self._commit(
                out, labels, key_list, cols, arrays, acc_corr, acc_corr_n, corr_sum, corr_n, need_labels
            )
            return

        out = batch_pack.add("out", ShmArray.create_empty((len(key_list), n_dates, n_f), np.float32))
        labels = None
        if need_labels:
            labels = batch_pack.add("labels", ShmArray.create_empty((n_dates, n_stocks, n_f), np.int8))
        panel = self._ensure_panel_pack()
        pool = self._ensure_pool(workers, panel)
        task_spec = self._task_spec(key_index, need_labels)
        # Balance the final wave and bound 60-day warmup work per task.
        waves = max(1, min(4, (n_dates + 79) // 80 // workers))
        count = workers * waves
        bounds = [(i * n_dates // count, (i + 1) * n_dates // count) for i in range(count)]
        batch_meta = batch_pack.meta()
        tasks = [(bound, batch_meta, task_spec) for bound in bounds]

        corr_sum = np.zeros((n_f, n_f), dtype=np.float64)
        corr_n = np.zeros((n_f, n_f), dtype=np.float64)
        try:
            done = 0
            policy = planner.policy
            scratch = planner.cost.scratch(n_f)

            def notify(message):
                frac = (batch_i + done / n_dates) / n_batches
                say("resource", "", 0.25 + 0.52 * frac, message)

            def finish_serial(t0, t1):
                self.close_pool()
                deadline = time.monotonic() + 30
                while not policy.fits(memory(), scratch):
                    if time.monotonic() >= deadline:
                        raise MemoryError("释放进程池后内存余量仍不足，请释放内存后重试")
                    time.sleep(1)
                sums, counts, errors = run_local(t0, t1)
                return dict(t0=t0, t1=t1, corr_sum=sums, corr_n=counts, errors=errors)

            for item in dispatch(pool, run_chunk_batch, tasks, self._pause, monitor,
                                 policy, notify, finish_serial, workers * scratch):
                corr_sum += item["corr_sum"]
                corr_n += item["corr_n"]
                self._record_errors(item.get("errors") or [])
                done += item["t1"] - item["t0"]
                frac = (batch_i + done / n_dates) / n_batches
                hi = item["t1"]
                date = self.store.dates[min(hi - 1, n_dates - 1)]
                say(
                    "daily",
                    date,
                    0.25 + 0.52 * frac,
                    f"日度 {date}  批次 {batch_i + 1}/{n_batches}  {done}/{n_dates} 日",
                )
            if done != n_dates:
                raise RuntimeError(f"日度评估不完整，已处理 {done}/{n_dates} 日")
            self._commit(
                out,
                labels,
                key_list,
                cols,
                arrays,
                acc_corr,
                acc_corr_n,
                corr_sum,
                corr_n,
                need_labels,
            )
        except BaseException:
            # Detach workers before the owning context releases the batch buffers.
            self.close_pool(abort=True)
            raise

    def close_pool(self, abort=False):
        if self._pool is not None:
            if abort:
                self._pool.terminate()
            else:
                self._pool.close()
            self._pool.join()
            self._pool = None
            self._pool_workers = 0

    def close(self) -> None:
        self.close_pool()
        if self._panel_pack is not None:
            # Cross-batch correlation still uses the mask after the mapping is released.
            try:
                mask = self._panel_pack.items.get("mask")
                if mask is not None:
                    self.store.mask = np.array(mask.array, copy=True, dtype=bool)
            finally:
                self._panel_pack.close_and_unlink()
                self._panel_pack = None
        # 跨批相关 / 写盘不再需要收益与风格面板
        self.store.fwd = {}
        self.store.market_fits = None
        self.store.x_t = None
        self.store.industry_ids = None
        self._style = None
        self._fwd_decay = None
        self._decay_h = ()

    def _ensure_pool(self, workers: int, panel: ShmPack):
        if self._pool is not None and self._pool_workers == workers:
            return self._pool
        self.close_pool()
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        self._pause = ctx.RawValue("b", 0)
        panel_spec = {
            "pause": self._pause,
            "panel": panel.meta(),
            "metric_names": [m.get_name() for m in self.metrics],
            "params": dict(self.params),
            "min_obs": self.min_obs,
            "n_quantiles": self.n_quantiles,
            "x_names": list(self.store.x_names),
            "decay_horizons": list(self._decay_h),
            "has_decay": "fwd_decay" in panel.items,
            "has_fwd_20": "fwd_20" in panel.items,
            "has_style": "style" in panel.items,
            "has_xt": "x_t" in panel.items,
            "size_col": self._size_col(),
        }
        self._pool = ctx.Pool(workers, initializer=init_worker_panel, initargs=(panel_spec,))
        self._pool_workers = workers
        return self._pool

    def _task_spec(self, key_index: Mapping[str, int], has_labels: bool) -> Dict[str, Any]:
        panel = self._panel_pack
        assert panel is not None
        return {
            "params": dict(self.params),
            "key_index": dict(key_index),
            "min_obs": self.min_obs,
            "n_quantiles": self.n_quantiles,
            "x_names": list(self.store.x_names),
            "decay_horizons": list(self._decay_h),
            "has_decay": "fwd_decay" in panel.items,
            "has_fwd_20": "fwd_20" in panel.items,
            "has_style": "style" in panel.items,
            "has_xt": "x_t" in panel.items,
            "has_labels": has_labels,
            "size_col": self._size_col(),
            "need_daily_corr": self.need_daily_corr,
        }

    def _record_errors(self, errors: Sequence[Mapping[str, Any]]) -> None:
        if not errors or len(self.metric_errors) >= 200:
            return
        dates = self.store.dates
        n = len(dates)
        for item in errors:
            if len(self.metric_errors) >= 200:
                break
            t = int(item.get("t", -1))
            date = dates[t] if 0 <= t < n else str(t)
            self.metric_errors.append(
                {
                    "metric": str(item.get("metric") or ""),
                    "date": date,
                    "error": str(item.get("error") or ""),
                }
            )

    def _ensure_panel_pack(self) -> ShmPack:
        if self._panel_pack is not None:
            return self._panel_pack
        pack = self._panel_pack = ShmPack()
        pack.add("mask", ShmArray.create(self.store.mask))
        self.store.mask = pack.items["mask"].array
        pack.add("fwd", ShmArray.create(self.store.fwd[int(self.store.horizon)]))
        # 主进程改挂 shm 视图，丢掉私有副本；worker 只读这份
        keep_fwd = {int(self.store.horizon): pack.items["fwd"].array}
        hold = self._fwd_hold()
        if hold is not None and int(self.store.horizon) != 20:
            pack.add("fwd_20", ShmArray.create(hold))
            keep_fwd[20] = pack.items["fwd_20"].array
        self.store.fwd = keep_fwd
        del hold
        if self._fwd_decay is not None:
            pack.add("fwd_decay", ShmArray.create(self._fwd_decay))
            self._fwd_decay = pack.items["fwd_decay"].array
        if self._style is not None:
            pack.add("style", ShmArray.create(self._style))
            self._style = pack.items["style"].array
        if self.store.x_t is not None:
            for key in ("industry_ids", "market_fits"):
                panel = getattr(self.store, key)
                if panel is not None:
                    pack.add(key, ShmArray.create(panel))
            if self.store.industry_ids is not None:
                self.store.industry_ids = pack.items["industry_ids"].array
            pack.add("x_t", ShmArray.create(self.store.x_t))
            self.store.x_t = pack.items["x_t"].array
        return pack

    def _commit(
        self,
        out: np.ndarray,
        labels: Optional[np.ndarray],
        key_list: List[str],
        cols: np.ndarray,
        arrays: Dict[str, np.ndarray],
        acc_corr: np.ndarray,
        acc_corr_n: np.ndarray,
        corr_sum: np.ndarray,
        corr_n: np.ndarray,
        need_labels: bool,
    ) -> None:
        for i, key in enumerate(key_list):
            dest = arrays.get(key)
            if dest is None or dest.ndim != 2:
                continue
            dest[:, cols] = out[i]
        if need_labels and labels is not None:
            for metric in self.label_metrics:
                turned = metric.compute_from_labels(labels, self.params)
                for key, arr in turned.items():
                    dest = arrays.get(key)
                    if dest is not None:
                        dest[:, cols] = arr
        if corr_sum.size:
            acc_corr[np.ix_(cols, cols)] += corr_sum
            acc_corr_n[np.ix_(cols, cols)] += corr_n

    def _style_stack(self) -> Optional[np.ndarray]:
        if not self.store.style or self.store.x_t is not None:
            return None
        n_dates, n_stocks = self.store.mask.shape
        stack = np.full((n_dates, n_stocks, len(RAW_STYLE_NAMES)), np.nan, dtype=np.float32)
        for i, name in enumerate(RAW_STYLE_NAMES):
            arr = self.store.style.get(name)
            if arr is not None:
                stack[:, :, i] = arr
        return stack

    def _decay_stack(self) -> Tuple[Optional[np.ndarray], Tuple[int, ...]]:
        from ..metrics.extra_ic_metrics import lag_fwd_stack

        h = int(self.store.horizon)
        keep = {k: v for k, v in self.store.fwd.items() if k in {h, 20}}
        if keep:
            self.store.fwd = keep
        if not any(m.get_name() == "ic_decay" for m in self.metrics):
            return None, ()
        main = self.store.fwd.get(h)
        if main is None:
            return None, ()
        lags = tuple(int(n) for n in DECAY_HORIZONS)
        return lag_fwd_stack(main, lags), lags

    def _fwd_hold(self) -> Optional[np.ndarray]:
        if 20 in self.store.fwd:
            return self.store.fwd[20]
        if int(self.store.horizon) == 20:
            return self.store.fwd.get(20) or self.store.fwd.get(int(self.store.horizon))
        return None

    def _size_col(self) -> int:
        try:
            return list(RAW_STYLE_NAMES).index("style_size")
        except ValueError:
            return 0
