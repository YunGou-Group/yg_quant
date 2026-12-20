"""Cooperative backpressure without discarding completed dates."""
from multiprocessing import TimeoutError as PoolTimeout
import time


def dispatch(pool, run_chunk, tasks, pause, monitor, policy, notify, finish_serial, scratch, grace=6.0):
    """Yield completed prefixes. An unchanged pool can resume after a short spike.

    If pressure persists, finish_serial releases the pool and computes the rest
    locally. Workers check one shared byte between dates, never OS counters.
    """
    pids = [worker.pid for worker in getattr(pool, "_pool", ()) if worker.pid]
    pause.value = 0
    while tasks:
        pending = []
        results = pool.imap_unordered(run_chunk, tasks)
        received = 0
        while received < len(tasks):
            monitor.sample(pids)
            if not pause.value and monitor.latest and not policy.fits(monitor.latest, 0):
                pause.value = 1
                monitor.pauses += 1
                notify("内存余量不足，正在暂停未完成的日期")
            try:
                item = results.next(timeout=monitor.interval)
            except PoolTimeout:
                continue
            received += 1
            if item["t1"] > item["t0"]:
                yield item
            if item["t1"] < item["requested_end"]:
                pending.append(((item["t1"], item["requested_end"]), *tasks[0][1:]))
        monitor.sample(pids, force=True)
        if not pending:
            pause.value = 0
            return
        deadline = time.monotonic() + grace
        while not policy.fits(monitor.latest, scratch) and time.monotonic() < deadline:
            time.sleep(0.5)
            monitor.sample(pids, force=True)
        if not policy.fits(monitor.latest, scratch) or monitor.pauses >= 2:
            monitor.serial_fallback = True
            notify("释放进程池，由主进程处理剩余日期")
            for bounds, *_ in pending:
                yield finish_serial(*bounds)
            return
        notify("内存余量已恢复，继续处理剩余日期")
        pause.value = 0
        tasks = pending
