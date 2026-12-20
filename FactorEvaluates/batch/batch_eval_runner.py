#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全库评估编排。"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from DataStore import FactorPanelLoader, default_adjust
from yg_quant_repo import default_eval_dir
from ..metric_discoverer import MetricDiscoverer
from .batch_result_writer import BatchResultWriter
from .cross_day_engine import CrossDayEngine
from .daily_matrix_engine import DailyMatrixEngine
from .factor_batch_loader import FactorBatchLoader
from .library_metric_engine import LibraryMetricEngine
from .shared_panel_store import SharedPanelStore
from .resource.estimator import GiB
from .resource.monitor import BatchMonitor, memory
from .resource.planner import Planner, Policy

ProgressFn = Callable[[str, str, float, str], None]


class BatchEvalRunner:
    def __init__(
        self,
        discoverer: Optional[MetricDiscoverer] = None,
        factor_loader: Optional[FactorPanelLoader] = None,
        batch_size: int = 32,
        n_workers: int = 0,
    ):
        self.discoverer = discoverer or MetricDiscoverer()
        self.factor_loader = factor_loader or FactorPanelLoader()
        self.batch_size = batch_size
        self.n_workers = n_workers

    def run(self, request: Mapping[str, Any], progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
        say = progress or (lambda *_a, **_k: None)
        t0 = time.perf_counter()
        start = request.get("start") or "2010-01-01"
        end = request.get("end")
        universe = str(request.get("universe") or "all")
        horizon = int(request.get("horizon") or 5)
        policy = Policy(
            target=float(request.get("memory_target", .85)),
            reserve=float(request.get("memory_reserve", .10)),
            adaptive=bool(request.get("adaptive_workers", True)),
        )
        params = dict(request.get("params") or {})
        params.setdefault("horizon", horizon)
        params.setdefault("universe", universe)
        params.setdefault("n_quantiles", int(request.get("n_quantiles") or 10))
        names = list(request.get("factors") or self.factor_loader.list_factors())
        names = [n for n in names if n and not str(n).startswith("style_")]
        if not names:
            raise ValueError("没有可评估的因子")
        # 目录检查放在跑批之前：run_id 非法或已存在时，别让用户等几小时才报错
        run_id = str(request.get("run_id") or uuid.uuid4().hex[:12])
        self._resolve_out_dir(
            run_id,
            request.get("output_dir"),
            overwrite=bool(request.get("overwrite")),
        )
        batch_size = max(1, int(request.get("batch_size") or self.batch_size or 32))
        n_workers = int(request.get("n_workers") if request.get("n_workers") is not None else self.n_workers)
        # 未传 xt 时保持旧行为（网页勾选了暴露就跑）；CLI 会显式传 True/False
        explicit_xt = "xt" in request or "xt_full" in request
        allow_xt = True if not explicit_xt else bool(request.get("xt") or request.get("xt_full"))
        planned = self.plan_metrics(
            self.discoverer,
            request.get("metrics"),
            allow_xt=allow_xt,
        )
        daily_metrics = planned["daily"]
        label_metrics = planned["label"]
        crossday_metrics = planned["crossday"]
        library_metrics = planned["library"]
        if request.get("xt_full"):
            xt_full = True
        elif explicit_xt:
            xt_full = False
            daily_metrics = [m for m in daily_metrics if m.get_name() != "attribution"]
            planned["need_xt"] = any(m.get_name() in {"exposure", "pure_ic"} for m in daily_metrics)
            planned["need_style"] = planned["need_xt"] or planned["need_style"]
        else:
            xt_full = any(m.get_name() == "attribution" for m in daily_metrics)
        attribution = any(m.get_name() == "attribution" for m in daily_metrics)
        # Selecting risk metrics must not change other metrics' minimum sample size.
        params["model_min_obs"] = int(params.get("min_obs", 20))
        params.setdefault("min_obs", 10)
        if not attribution:
            crossday_metrics = [m for m in crossday_metrics if m.get_name() != "attribution"]
        need_xt = planned["need_xt"]
        need_style = planned["need_style"]
        need_decay = any(m.get_name() == "ic_decay" for m in daily_metrics)
        from ..metrics.extra_ic_metrics import DECAY_HORIZONS

        if not policy.fits(memory(), 0):
            raise MemoryError("当前可用内存或提交额度已低于预留要求，尚未加载行情，请先释放内存")
        store = SharedPanelStore(
            start=start,
            end=end,
            universe=universe,
            horizon=horizon,
            decay_horizons=DECAY_HORIZONS if need_decay else (),
            load_style=need_style,
            load_xt=need_xt,
            xt_full=bool(xt_full),
            style_weighting=params.get("style_weighting", "market_cap") if attribution else None,
            model_min_obs=params["model_min_obs"],
            factor_loader=self.factor_loader,
            progress=say,
        )
        n_dates = len(store.dates)
        n_factors = len(names)
        name_index = {name: i for i, name in enumerate(names)}
        dummy = self._probe_keys(
            list(daily_metrics) + list(label_metrics),
            params,
            n_q=int(params["n_quantiles"]),
            x_names=list(store.x_names),
        )
        shared = {}
        if attribution:
            if store.market_fits is None:
                raise ValueError("风格归因需要 style_size 和市场回归")
            from ..exposure_engine import is_industry_col
            shared = {f"f_{key}": store.market_fits[:, [i]]
                      for i, key in enumerate(store.x_names)
                      if key != "intercept" and not is_industry_col(key)}
            for i, key in enumerate(("model_count", "model_rank", "model_columns")):
                shared[key] = store.market_fits[:, [i - 3]]
            dummy.difference_update(shared)
        result_bytes = len(dummy) * n_dates * n_factors * 4 + n_factors**2 * 16
        if not policy.fits(memory(), result_bytes):
            raise MemoryError("结果矩阵超出安全内存预算，请缩短日期区间或减少评估指标")
        arrays: Dict[str, np.ndarray] = {
            key: np.full((n_dates, n_factors), np.nan, dtype=np.float32) for key in dummy
        }
        acc_corr = np.zeros((n_factors, n_factors), dtype=np.float64)
        acc_corr_n = np.zeros((n_factors, n_factors), dtype=np.float64)
        engine = DailyMatrixEngine(
            store,
            daily_metrics,
            params,
            label_metrics=label_metrics,
            need_daily_corr=planned["need_daily_corr"],
        )
        loader = FactorBatchLoader(store, self.factor_loader, batch_size=batch_size)
        requested_workers, requested_batch_size = n_workers, batch_size
        cost = engine.batch_cost(len(arrays), loader.read_width)
        planner = Planner(policy, cost, min(batch_size, n_factors), requested_workers, memory())
        loader.batch_size = batch_size = planner.width
        chunks = loader.chunks(names)
        n_batches = len(chunks)
        available = memory()
        n_workers = planner.fresh(available, batch_size)
        say(
            "setup", "", 0.24,
            f"{n_factors} 个因子, {n_dates} 日, 每批最多 {batch_size} 个, 初始 {n_workers} 进程; "
            f"立方 {cost.cube(batch_size) / GiB:.2f} GiB, 可用 {available.available / GiB:.2f} GiB, "
            f"目标 {policy.target:.0%}, 预留至少 {policy.reserve:.0%}",
        )
        try:
            for b, chunk in enumerate(chunks):
                n_workers = engine.prepare(planner, n_workers, len(chunk))
                say("load_factors", chunk[0], 0.25 + 0.52 * b / n_batches,
                    f"读取因子批次 {b + 1}/{n_batches}，{n_workers} 进程")
                monitor = BatchMonitor()
                n_workers = engine.run(
                    chunk, loader, acc_corr, acc_corr_n, arrays, name_index, planner=planner,
                    monitor=monitor, progress=say, n_workers=n_workers, batch_i=b, n_batches=n_batches,
                )
                monitor.sample(force=True)
                planned_workers = planner.after(monitor, n_workers, len(chunk), n_batches - b - 1)
                row = planner.history[-1]
                detail = (f"批次 {b + 1}/{n_batches}，{n_workers} 进程，"
                          f"最低可用 {monitor.low.available / GiB:.2f} GiB"
                          f"（{row['min_available_ratio']:.1%}），CPU 平均 {row['cpu_percent']:.1f}%")
                if monitor.low.commit_limit:
                    detail += f"，最低提交余量 {monitor.low.commit_free / GiB:.2f} GiB"
                detail += f"，{row['factor_days_per_sec']:.1f} 因子日/秒"
                if planned_workers != n_workers:
                    detail += f"，下批计划 {planned_workers} 进程"
                say("resource", "", 0.25 + 0.52 * (b + 1) / n_batches, detail)
                n_workers = planned_workers
        finally:
            engine.close()
        if engine.metric_errors:
            out_dir = self._resolve_out_dir(
                run_id,
                request.get("output_dir"),
                overwrite=True,
            )
            fail_meta = {
                "run_id": run_id,
                "success": False,
                "metric_errors": engine.metric_errors,
                "n_metric_errors": len(engine.metric_errors),
            }
            BatchResultWriter(out_dir).write_meta(fail_meta)
            sample = engine.metric_errors[0]
            raise RuntimeError(
                f"已选指标计算失败 {len(engine.metric_errors)} 次，"
                f"例如 {sample.get('metric')} @ {sample.get('date')}: {sample.get('error')}"
            )
        if planned["need_daily_corr"] and n_batches > 1:
            self._accumulate_cross_batch_corr(
                loader,
                names,
                store,
                acc_corr,
                acc_corr_n,
                name_index,
                min_obs=int(params["min_obs"]),
                stride=max(1, int(request.get("corr_date_stride") or 1)),
                progress=say,
            )
        say("crossday", "", 0.78, "跨日派生")
        arrays.update(shared)
        arrays = CrossDayEngine().run(arrays, params, crossday_metrics)
        shared_keys = {key for key in arrays if key in shared or
                       (key.startswith("ma_f_") and key[3:] in shared) or
                       (key.startswith("cum_f_") and key[4:] in shared)}
        for key in shared_keys:
            arrays[key] = np.broadcast_to(arrays[key], (n_dates, n_factors))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_corr = np.where(acc_corr_n > 0, acc_corr / acc_corr_n, np.nan)
        np.fill_diagonal(mean_corr, 1.0)
        say("library", "", 0.86, "库级指标")
        library = LibraryMetricEngine().run(
            library_metrics,
            names,
            store.dates,
            arrays.get("rank_ic", np.full((n_dates, n_factors), np.nan)),
            mean_corr,
            params,
        )
        out_dir = self._resolve_out_dir(
            run_id,
            request.get("output_dir"),
            overwrite=bool(request.get("overwrite")),
        )
        writer = BatchResultWriter(out_dir)
        say("write", "", 0.9, "写入 parquet")
        for key, arr in arrays.items():
            if arr.ndim == 2 and arr.shape[0] == n_dates:
                if key in shared_keys:
                    writer.write_daily(key, arr[:, :1], store.dates, ["__market__"])
                else:
                    writer.write_daily(key, arr, store.dates, names)
        summary = writer.write_summary(arrays, names)
        writer.write_library(library)
        elapsed = time.perf_counter() - t0
        daily_names = [m.get_name() for m in daily_metrics]
        crossday_names = [m.get_name() for m in crossday_metrics]
        label_names = [m.get_name() for m in label_metrics]
        library_names = [m.get_name() for m in library_metrics]
        meta = {
            "run_id": run_id,
            "start": store.dates[0],
            "end": store.dates[-1],
            "primary_label_end": store.primary_label_end,
            "adjust": default_adjust(),
            "n_quantiles": int(params["n_quantiles"]),
            "universe": universe,
            "horizon": horizon,
            "n_factors": n_factors,
            "n_dates": n_dates,
            "batch_size": batch_size,
            "n_workers": n_workers,
            "resource": {
                "target": policy.target, "reserve": policy.reserve,
                "adaptive": policy.adaptive and requested_workers <= 0,
                "requested_workers": requested_workers, "requested_batch_size": requested_batch_size,
                "physical_bytes": available.total, "commit_limit_bytes": available.commit_limit or None,
                "source_stocks": store.source_stocks, "active_stocks": len(store.symbols),
                "batch_cube_bytes": cost.cube(batch_size), "batch_fixed_bytes": cost.fixed(batch_size),
                "batches": planner.history,
            },
            "dtype_daily": "float32",
            "precision_note": "日度输出 float32，与单因子 float64 允许约 1e-6 量级差",
            "metrics": sorted(set(daily_names + crossday_names + label_names + library_names)),
            "daily_metrics": daily_names,
            "crossday_metrics": crossday_names,
            "label_metrics": label_names,
            "library_metrics": library_names,
            "daily_keys": sorted(arrays.keys()),
            "has_xt": bool(store.x_names),
            "shared_daily_keys": sorted(shared_keys),
            "style_weighting": params.get("style_weighting", "market_cap") if attribution else None,
            "model_min_obs": params["model_min_obs"] if need_xt else None,
            "xt_full": bool(xt_full),
            "x_t_cols": list(store.x_names),
            "has_style": bool(store.style) or store.x_t is not None or planned["need_style"],
            "elapsed_sec": elapsed,
            "output_dir": str(out_dir),
        }
        label = str(request.get("label") or "").strip()[:80]
        if label:
            meta["label"] = label
        writer.write_meta(meta)
        say("done", run_id, 1.0, f"完成 {elapsed / 60:.1f} min")
        return {"run_id": run_id, "output_dir": str(out_dir), "meta": meta, "n_rows": int(len(summary))}

    @staticmethod
    def _accumulate_cross_batch_corr(
        loader: FactorBatchLoader,
        names: Sequence[str],
        store: SharedPanelStore,
        acc_corr: np.ndarray,
        acc_corr_n: np.ndarray,
        name_index: Mapping[str, int],
        min_obs: int,
        stride: int,
        progress: ProgressFn,
    ) -> None:
        """补齐跨批因子对的相关块。

        主循环只在每批内部算相关，非对角块会全是 NaN，导致 factor_corr /
        family_redundancy 只能看到同批因子。每批立方只加载并截面排名一次，
        秩缓存到临时文件后按批对累加。日期可用 corr_date_stride 抽样降成本。
        """
        from ..matrix_utils import accumulate_spearman_cross_corr, rank_cube_masked

        chunks = loader.chunks(list(names))
        if len(chunks) < 2:
            return
        n_batches = len(chunks)
        n_pairs = n_batches * (n_batches - 1) // 2
        cols = [np.array([name_index[n] for n in chunk], dtype=int) for chunk in chunks]
        stride = max(1, int(stride))
        sampled_mask = store.mask[::stride]
        tmpdir = tempfile.mkdtemp(prefix="yg_cross_corr_")
        paths: List[str] = []
        try:
            for i, chunk in enumerate(chunks):
                progress(
                    "cross_corr",
                    "",
                    0.78,
                    f"截面排名 {i + 1}/{n_batches}",
                )
                cube = loader.load_cube(chunk)[::stride]
                path = os.path.join(tmpdir, f"r{i}.npy")
                # Window the rank conversion, rather than allocating a second
                # full float64 cube and a third float32 copy.
                ranked = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=cube.shape)
                try:
                    block = max(1, (64 << 20) // max(1, cube[0].nbytes * 2))
                    for start in range(0, len(cube), block):
                        window = slice(start, start + block)
                        ranked[window] = rank_cube_masked(
                            cube[window], sampled_mask[window], min_obs=min_obs,
                        )
                finally:
                    del cube, ranked
                paths.append(path)
            done = 0
            for i in range(n_batches):
                ranked_i = np.load(paths[i], mmap_mode="r")
                try:
                    for j in range(i + 1, n_batches):
                        progress(
                            "cross_corr",
                            "",
                            0.78,
                            f"跨批因子相关 {done + 1}/{n_pairs}",
                        )
                        ranked_j = np.load(paths[j], mmap_mode="r")
                        try:
                            block, block_n = accumulate_spearman_cross_corr(
                                ranked_i,
                                ranked_j,
                                sampled_mask,
                                min_obs=min_obs,
                            )
                        finally:
                            del ranked_j
                        acc_corr[np.ix_(cols[i], cols[j])] += block
                        acc_corr_n[np.ix_(cols[i], cols[j])] += block_n
                        acc_corr[np.ix_(cols[j], cols[i])] += block.T
                        acc_corr_n[np.ix_(cols[j], cols[i])] += block_n.T
                        done += 1
                finally:
                    del ranked_i
        finally:
            gc.collect()
            shutil.rmtree(tmpdir, ignore_errors=True)

    @staticmethod
    def plan_metrics(
        discoverer: MetricDiscoverer,
        selected=None,
        *,
        allow_xt: bool = True,
    ) -> Dict[str, Any]:
        xt_names = {"exposure", "pure_ic", "attribution"}
        wanted = None
        if selected:
            # 全库批跑会同时带 single + library 名；resolve(single) 会拒库级，这里拆开
            library_catalog = {
                m.get_name() for m in discoverer.metrics_for("library")
            }
            single_selected = [
                str(name) for name in selected if str(name) not in library_catalog
            ]
            library_selected = {
                str(name) for name in selected if str(name) in library_catalog
            }
            wanted = set(library_selected)
            if single_selected:
                resolved = discoverer.resolve(single_selected, eval_scope="single")
                wanted |= {m.get_name() for m in resolved}
        single_metrics = discoverer.metrics_for("single")
        matrix_metrics = [
            m
            for m in single_metrics
            if m.has_matrix() and (wanted is None or m.get_name() in wanted)
        ]
        label_metrics = [
            m
            for m in single_metrics
            if m.has_label_history() and (wanted is None or m.get_name() in wanted)
        ]
        crossday_metrics = [
            m
            for m in single_metrics
            if m.has_crossday() and (wanted is None or m.get_name() in wanted)
        ]
        if matrix_metrics:
            ordered = discoverer.resolve(
                [m.get_name() for m in matrix_metrics], eval_scope="single"
            )
            daily_metrics = [m for m in ordered if m.has_matrix()]
        else:
            daily_metrics = []
        library_metrics = discoverer.metrics_for("library")
        if wanted is not None:
            library_metrics = [m for m in library_metrics if m.get_name() in wanted]
        if not allow_xt:
            daily_metrics = [m for m in daily_metrics if m.get_name() not in xt_names]
            label_metrics = [m for m in label_metrics if m.get_name() not in xt_names]
            crossday_metrics = [
                m for m in crossday_metrics if m.get_name() not in xt_names
            ]
        need_daily_corr = any(
            m.get_name() in {"factor_corr", "family_redundancy"} for m in library_metrics
        )
        need_xt = any(m.get_name() in xt_names for m in daily_metrics)
        need_style = need_xt or any(
            "style_raw" in getattr(m, "engine_requires", ()) for m in daily_metrics
        )
        return {
            "wanted": wanted,
            "daily": daily_metrics,
            "label": label_metrics,
            "crossday": crossday_metrics,
            "library": library_metrics,
            "need_xt": need_xt,
            "need_style": need_style,
            "need_daily_corr": need_daily_corr,
        }

    @staticmethod
    def _probe_keys(metrics: Sequence, params: dict, n_q: int, x_names: Optional[Sequence[str]] = None) -> set:
        from ..context import BatchEvalContext
        from ..metrics.extra_ic_metrics import DECAY_HORIZONS
        from ..metrics.statistics_metrics import AUTOCORR_LAGS

        keys = set()
        dummy = BatchEvalContext(
            factors=np.zeros((40, 1), dtype=np.float64),
            returns=np.zeros(40, dtype=np.float64),
            mask=np.ones(40, dtype=bool),
            n_quantiles=n_q,
        )
        dummy.intermediates["quantile_labels"] = np.ones((40, 1), dtype=np.int32)
        dummy.intermediates["fwd_decay"] = np.zeros((len(DECAY_HORIZONS), 40), dtype=np.float64)
        dummy.intermediates["decay_horizons"] = tuple(int(n) for n in DECAY_HORIZONS)
        dummy.intermediates["fwd_20"] = np.zeros(40, dtype=np.float64)
        names = [str(n) for n in (x_names or ())]
        if not names:
            names = ["intercept", "style_size", "style_beta", "ind_801010"]
        dummy.intermediates["x_t"] = np.zeros((40, len(names)), dtype=np.float64)
        dummy.intermediates["x_names"] = names
        dummy.intermediates["factor_ranks_full"] = np.zeros((40, 1), dtype=np.float64)
        dummy.intermediates["rank_ring"] = np.full((max(AUTOCORR_LAGS), 40, 1), np.nan, dtype=np.float64)
        dummy_labels = np.ones((8, 40, 1), dtype=np.int8)
        for metric in metrics:
            if metric.has_matrix():
                try:
                    keys.update(metric.compute_matrix(dummy, params).keys())
                except Exception:
                    keys.add(metric.get_name())
            if metric.has_label_history():
                try:
                    keys.update(metric.compute_from_labels(dummy_labels, params).keys())
                except Exception:
                    keys.add(metric.get_name())
        return keys

    @staticmethod
    def _resolve_out_dir(
        run_id: str, output_dir: Optional[str], overwrite: bool = False
    ) -> Path:
        """run 目录必须落在 runs 根目录下，且默认不覆盖已有结果。"""
        from ..query.datasets import resolve_output_dir

        out_dir = resolve_output_dir(run_id, output_dir)
        if out_dir.exists() and not overwrite:
            raise FileExistsError(
                f"数据集 {run_id} 已存在，换个 run_id 或显式传 overwrite=true"
            )
        return out_dir

    @staticmethod
    def _default_runs() -> Path:
        path = default_eval_dir() / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path
