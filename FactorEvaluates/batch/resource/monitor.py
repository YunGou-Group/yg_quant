"""Read-only OS counters. Physical memory and Windows commit are separate limits."""
from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass

import psutil


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )
    ] + [(name, ctypes.c_uint32) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


@dataclass(frozen=True)
class Memory:
    total: int
    available: int
    commit_limit: int = 0
    commit_free: int = 0

    def remaining(self, ratio: float, reserve: int = 0):
        free = self.available - max(reserve, int(self.total * (1 - ratio)))
        commit = self.commit_free - int(self.commit_limit * (1 - ratio)) if self.commit_limit else None
        return free, commit


def memory() -> Memory:
    if sys.platform == "win32":
        info = _PerformanceInfo()
        info.cb = ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            page = info.PageSize
            return Memory(info.PhysicalTotal * page, info.PhysicalAvailable * page,
                          info.CommitLimit * page, (info.CommitLimit - info.CommitTotal) * page)
    vm = psutil.virtual_memory()
    return Memory(vm.total, vm.available)


class BatchMonitor:
    """Sample the parent and its own pool only, never sum worker RSS."""

    def __init__(self, interval=3.0):
        self.interval = interval
        self.started = time.monotonic()
        self.next_sample = self.started
        self.low = memory()
        self.latest = None
        self.serial_fallback = False
        self.pauses = 0
        self.worker_private = self.worker_commit = 0
        self.samples = 0
        self.parent_private = 0
        self.processes = {}
        self.cpu_total = 0.
        self.cpu_seconds = 0.
        self.sample_seconds = 0.
        self.last_cpu = self.started
        psutil.cpu_percent(None)

    def sample(self, pids=(), *, force=False):
        now = time.monotonic()
        if not force and now < self.next_sample:
            return
        sample_start = time.perf_counter()
        self.next_sample = now + self.interval
        self.latest = current = memory()
        self.low = Memory(current.total, min(self.low.available, current.available),
                          current.commit_limit, min(self.low.commit_free, current.commit_free))
        self.samples += 1
        elapsed = now - self.last_cpu
        self.last_cpu = now
        self.cpu_total += psutil.cpu_percent(None) * elapsed
        self.cpu_seconds += elapsed
        try:
            parent = psutil.Process().memory_info()
            self.parent_private = max(self.parent_private, getattr(parent, "private", parent.rss))
        except psutil.Error:
            pass
        for pid in pids:
            try:
                if pid not in self.processes:
                    self.processes[pid] = psutil.Process(pid)
                proc = self.processes[pid]
                info = proc.memory_info()
                self.worker_commit = max(self.worker_commit, getattr(info, "peak_pagefile", 0),
                                         getattr(info, "private", 0))
                # Windows private committed bytes and RSS both bound private resident
                # memory. Avoid walking the entire working set to compute USS.
                if hasattr(info, "private"):
                    private = min(info.private, info.rss)
                else:
                    private = getattr(proc.memory_full_info(), "uss", 0)
                self.worker_private = max(self.worker_private, private)
            except (psutil.Error, OSError, NotImplementedError):
                continue
        self.sample_seconds += time.perf_counter() - sample_start

    @property
    def cpu(self):
        return self.cpu_total / max(1e-6, self.cpu_seconds)

    def report(self, workers, days, factors):
        duration = max(time.monotonic() - self.started, 1e-6)
        return {
            "workers": workers, "factors": factors, "samples": self.samples,
            "seconds": round(duration, 3), "factor_days_per_sec": round(days * factors / duration, 2),
            "sample_seconds": round(self.sample_seconds, 4),
            "pressure_pauses": self.pauses, "serial_fallback": self.serial_fallback,
            "cpu_percent": round(self.cpu, 1), "min_available_bytes": self.low.available,
            "min_available_ratio": round(self.low.available / self.low.total, 4),
            "min_commit_free_ratio": (round(self.low.commit_free / self.low.commit_limit, 4)
                                      if self.low.commit_limit else None),
            "min_commit_free_bytes": self.low.commit_free if self.low.commit_limit else None,
            "max_worker_private_bytes": self.worker_private,
            "peak_worker_commit_bytes": self.worker_commit,
            "max_parent_private_bytes": self.parent_private,
        }
