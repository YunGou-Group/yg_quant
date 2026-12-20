"""Resource budgeting and numerical equivalence across worker/batch boundaries."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from FactorEvaluates.batch import shared_panel_store
from FactorEvaluates.batch.batch_eval_runner import BatchEvalRunner
from FactorEvaluates.batch.factor_batch_loader import FactorBatchLoader
from FactorEvaluates.batch.day_worker import evaluate_date_range
from FactorEvaluates.batch.resource.estimator import BatchCost, GiB, MiB
from FactorEvaluates.batch.resource.monitor import BatchMonitor, Memory
from FactorEvaluates.batch.resource.planner import Planner, Policy
from FactorEvaluates.batch.shared_mem import ShmArray, ShmPack
from FactorEvaluates.metrics.statistics_metrics import AUTOCORR_LAGS, FactorAutocorrMetric
from FactorEvaluates.matrix_utils import rank_cols_ordinal, pearson_cols
from FactorEvaluates.query import datasets


COST = BatchCost(1687, 2126, 360, 6, True, 60, 6097)
FREE = Memory(32 * GiB, 15 * GiB, 48 * GiB, 24 * GiB)


def test_budget_accounts_only_for_incremental_allocations(monkeypatch):
    monkeypatch.setattr("FactorEvaluates.batch.resource.planner.worker_limit", lambda *_: 24)
    plan = Planner(Policy(), COST, 32, 0, FREE)
    workers = plan.fresh(FREE, 32)
    assert 5 < workers < 24
    assert COST.cube(32) == 1687 * 2126 * 32 * 4
    ram, commit = FREE.remaining(.85)
    assert workers * plan.worker.physical + COST.fixed(32) <= ram
    assert workers * plan.worker.commit + COST.fixed(32) <= commit
    # A high commit charge must constrain the pool even with ample physical RAM.
    tight = Memory(32 * GiB, 15 * GiB, 48 * GiB, 9 * GiB)
    assert plan.fresh(tight, 32) == 1
    assert plan.after_load(FREE, 32, workers, resident=True) == workers
    assert plan.after_load(Memory(32 * GiB, 3 * GiB), 32, workers, resident=True) == 0
    assert plan.after_load(Memory(32 * GiB, 4 * GiB), 32, workers, resident=False) == 1
    with pytest.raises(ValueError):
        Policy(reserve=.05)
    with pytest.raises(ValueError):
        Policy(target=.91)
    low = Memory(32 * GiB, int(3.8 * GiB))
    smaller = Planner(Policy(), COST, 32, 0, low)
    assert 1 <= smaller.width < 32
    assert smaller.fresh(low, smaller.width) == 1
    with pytest.raises(MemoryError):
        plan.fresh(Memory(32 * GiB, 3 * GiB), 1)


def observation(low=FREE, cpu=45, seconds=90):
    monitor = BatchMonitor()
    monitor.low = low
    monitor.samples = 10
    monitor.cpu_seconds = seconds
    monitor.cpu_total = cpu * seconds
    monitor.started -= seconds
    monitor.worker_private = 512 * MiB
    monitor.worker_commit = 1400 * MiB
    return monitor


def test_calibration_growth_cooldown_and_backoff(monkeypatch):
    monkeypatch.setattr("FactorEvaluates.batch.resource.planner.worker_limit", lambda *_: 16)
    plan = Planner(Policy(), COST, 32, 0, FREE)
    assert plan.after(observation(cpu=95), 5, 32, 8) == 5
    assert plan.after(observation(), 5, 32, 7) == 7
    assert plan.after(observation(), 7, 32, 6) == 7
    assert plan.after(observation(), 7, 32, 5) == 9
    assert plan.after(observation(seconds=140), 9, 32, 4) == 7
    assert plan.after(observation(Memory(32 * GiB, 3 * GiB)), 7, 32, 3) < 7
    recovered = observation(Memory(32 * GiB, 2 * GiB))
    recovered.latest = FREE
    assert plan.after(recovered, 7, 32, 2) == 7
    manual = Planner(Policy(), COST, 32, 5, FREE)
    assert manual.after(observation(), 5, 32, 4) == 5
    assert manual.after(observation(Memory(32 * GiB, 3 * GiB)), 5, 32, 2) < 5


def test_ring_preserves_exact_lags_after_wrap_and_chunk_restart():
    rng = np.random.default_rng(740)
    t, n, p = 175, 65, 3
    cube = rng.integers(1, 10, size=(t, n, p)).astype("f4")
    cube[::7, :6, 1] = np.nan
    mask = rng.random((t, n)) > .1
    mask[63] = False
    out = np.full((len(AUTOCORR_LAGS), t, p), np.nan, dtype=np.float32)
    for start, stop in [(0, 90), (90, 175)]:
        _, _, errors = evaluate_date_range(
            cube=cube, mask=mask, fwd=np.ones(mask.shape), fwd_decay=None, decay_horizons=(),
            style=None, x_t=None, x_names=[], out=out, labels=None,
            key_index={f"factor_autocorr_{lag}d": i for i, lag in enumerate(AUTOCORR_LAGS)},
            metrics=[FactorAutocorrMetric()], params={}, t0=start, t1=stop,
            min_obs=10, n_quantiles=10, size_col=0,
        )
        assert not errors
    ranks = [rank_cols_ordinal(np.where(mask[i, :, None], cube[i], np.nan)) for i in range(t)]
    expected = np.full_like(out, np.nan)
    for j, lag in enumerate(AUTOCORR_LAGS):
        for i in range(lag, t):
            expected[j, i] = pearson_cols(ranks[i], ranks[i - lag], min_obs=10)
    np.testing.assert_array_equal(out, expected)


def test_direct_fill_and_cleanup_on_loader_error(monkeypatch):
    dates = ["2025-01-01", "2025-01-02"]
    store = SimpleNamespace(dates=dates, symbols=["X", "Y"])
    seen = []

    class Loader:
        def load_many(self, names, **kwargs):
            seen.append(list(names))
            if "error" in names:
                raise RuntimeError("injected")
            return {"x": pd.DataFrame({"Y": [5., 7.]}, index=pd.to_datetime(dates[::-1]))}

    monkeypatch.setattr(FactorBatchLoader, "read_width", property(lambda self: 1))
    loader = FactorBatchLoader(store, Loader())
    with pytest.raises(RuntimeError, match="injected"):
        with ShmPack() as pack:
            cube = pack.add("cube", ShmArray.create_empty((2, 2, 2), np.float32, initialize=False))
            meta = pack.meta()["cube"]
            loader.fill_cube(["x", "missing"], cube)
            np.testing.assert_array_equal(cube[:, 1, 0], [7., 5.])
            assert np.isnan(cube[:, 0]).all() and np.isnan(cube[:, :, 1]).all()
            loader.fill_cube(["error"], cube[:, :, :1])
    assert seen == [["x"], ["missing"], ["error"]]
    with pytest.raises(FileNotFoundError):
        ShmArray.attach(meta)


def test_switch_pool_and_trim_only_never_active_symbols(tmp_path, monkeypatch):
    rng = np.random.default_rng(49)
    dates = pd.bdate_range("2025-01-01", periods=166).strftime("%Y-%m-%d")
    columns = [f"S{i}" for i in range(45)]
    mask = pd.DataFrame(False, index=dates, columns=columns)
    mask.iloc[:80, :32] = True
    mask.iloc[80:, 4:36] = True

    class Market:
        storage = None
        _field_panels = {}

        def load_open(self):
            return prices.copy()

    prices = pd.DataFrame(rng.uniform(10, 11, size=mask.shape), index=dates, columns=columns)
    panels = {name: prices * (i + 1) for i, name in enumerate(["A", "B", "C"])}

    class Loader:
        def load_many(self, names, **kwargs):
            assert len(kwargs["symbols"]) == 36
            return {name: panels[name] for name in names}

    monkeypatch.setattr(shared_panel_store, "MarketPanelLoader", Market)
    monkeypatch.setattr(shared_panel_store, "build_universe_mask", lambda *args: mask)
    monkeypatch.setattr(datasets, "runs_root", lambda: tmp_path)
    opts = {"metrics": ["factor_autocorr", "rank_ic", "quantile_turnover"],
            "factors": list(panels), "batch_size": 1}
    runner = BatchEvalRunner(factor_loader=Loader())
    runner.run(dict(opts, n_workers=1, run_id="serial"))
    after = Planner.after

    def resize(self, *args):
        after(self, *args)
        return (1, 2, 2)[len(self.history) - 1]

    monkeypatch.setattr(Planner, "after", resize)
    monkeypatch.setattr("FactorEvaluates.batch.resource.planner.worker_limit", lambda *_: 2)
    monkeypatch.setattr("FactorEvaluates.batch.batch_eval_runner.memory", lambda: FREE)
    monkeypatch.setattr("FactorEvaluates.batch.daily_matrix_engine.memory", lambda: FREE)
    # A brief shortage before workers start must not skip/duplicate any dates.
    sample = BatchMonitor.sample
    shortage = [True]

    def inject_pressure(self, pids=(), *, force=False):
        sample(self, pids, force=force)
        if pids and shortage:
            shortage.pop()
            self.latest = Memory(32 * GiB, 2 * GiB)
        elif force:
            self.latest = FREE

    monkeypatch.setattr(BatchMonitor, "sample", inject_pressure)
    result = runner.run(dict(opts, n_workers=2, run_id="mixed"))
    stats = result["meta"]["resource"]
    assert [b["workers"] for b in stats["batches"]] == [2, 1, 2]
    assert stats["batches"][0]["pressure_pauses"] == 1
    assert not stats["batches"][0]["serial_fallback"]
    assert stats["active_stocks"] == 36 and stats["source_stocks"] == 45
    for path in (tmp_path / "serial" / "daily").glob("*.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(path),
                                      pd.read_parquet(tmp_path / "mixed" / "daily" / path.name))


@pytest.mark.parametrize("stride", [1, 3, 100])
def test_cross_batch_rank_cache_preserves_sample_dates(stride, monkeypatch):
    from FactorEvaluates import matrix_utils
    # Compare the sampled disk cache against dense ranks with strided accumulation.
    monkeypatch.setattr(matrix_utils, "_rank_cube_masked_nb", None)
    rng = np.random.default_rng(122)
    cube = rng.integers(0, 10, size=(19, 40, 3)).astype(np.float32)
    cube[::2, :5, 0] = np.nan
    mask = rng.random((19, 40)) > .2
    mask[6] = False
    store = SimpleNamespace(mask=mask)
    loader = FactorBatchLoader(store, None, batch_size=2)
    names = ["A", "B", "C"]
    positions = {name: i for i, name in enumerate(names)}
    monkeypatch.setattr(loader, "load_cube", lambda chunk: cube[:, :, [positions[x] for x in chunk]])
    total = np.zeros((3, 3))
    count = np.zeros_like(total)
    BatchEvalRunner._accumulate_cross_batch_corr(
        loader, names, store, total, count, positions, 10, stride, lambda *_: None,
    )
    ranked = matrix_utils.rank_cube_masked(cube, mask, min_obs=10).astype(np.float32)
    sums, counts = matrix_utils.accumulate_spearman_cross_corr(
        ranked[:, :, :2], ranked[:, :, 2:], mask, min_obs=10, stride=stride,
    )
    np.testing.assert_array_equal(total[:2, 2:], sums)
    np.testing.assert_array_equal(count[:2, 2:], counts)
    np.testing.assert_array_equal(total, total.T)


@pytest.mark.parametrize("recovered", [True, False])
def test_dispatch_resumes_only_unfinished_dates(recovered):
    from FactorEvaluates.batch.resource.dispatch import dispatch
    low = Memory(32 * GiB, 2 * GiB)
    monitor = BatchMonitor()
    pause = SimpleNamespace(value=0)

    def sample(*args, force=False):
        monitor.latest = FREE if recovered and (force or monitor.pauses) else low

    monitor.sample = sample

    class Results:
        def __init__(self, tasks):
            self.tasks = iter(tasks)

        def next(self, timeout):
            (lo, hi), *_ = next(self.tasks)
            stop = min(hi, lo + 3) if pause.value else hi
            return dict(t0=lo, t1=stop, requested_end=hi)

    pool = SimpleNamespace(imap_unordered=lambda fn, tasks: Results(tasks))
    parts = list(dispatch(
        pool, None, [((0, 12),), ((12, 21),)], pause, monitor, Policy(), lambda *_: None,
        lambda lo, hi: dict(t0=lo, t1=hi), 64 * MiB, grace=0,
    ))
    assert monitor.serial_fallback == (not recovered)
    assert monitor.pauses == 1
    assert sorted(i for item in parts for i in range(item["t0"], item["t1"])) == list(range(21))


def test_worker_sampling_does_not_count_shared_rss(monkeypatch):
    from FactorEvaluates.batch.resource import monitor as counters
    info = SimpleNamespace(private=140 * MiB, rss=2 * GiB, peak_pagefile=195 * MiB)
    worker = SimpleNamespace(memory_info=lambda: info)
    monkeypatch.setattr(counters.psutil, "Process", lambda *args: worker)
    monitor = BatchMonitor()
    monitor.sample([123, 456], force=True)
    assert monitor.worker_private == 140 * MiB
    assert monitor.worker_commit == 195 * MiB


def test_preflight_stops_before_loading_market_when_already_below_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "runs_root", lambda: tmp_path)
    monkeypatch.setattr("FactorEvaluates.batch.batch_eval_runner.memory",
                        lambda: Memory(32 * GiB, 2 * GiB))
    monkeypatch.setattr(shared_panel_store, "MarketPanelLoader",
                        lambda: pytest.fail("loaded prices while already over budget"))
    with pytest.raises(MemoryError, match="尚未加载行情"):
        BatchEvalRunner(factor_loader=SimpleNamespace()).run({
            "metrics": ["rank_ic"], "factors": ["A"], "run_id": "low-memory",
        })
