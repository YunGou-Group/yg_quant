"""Budget and resize only at batch boundaries, using observed high water marks."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import psutil

from .estimator import BatchCost, GiB, WorkerCost
from .monitor import Memory


@dataclass(frozen=True)
class Policy:
    target: float = .85
    reserve: float = .10
    adaptive: bool = True

    def __post_init__(self):
        if not (.10 <= self.reserve < 1 and 0 < self.target < 1 - self.reserve):
            raise ValueError("内存预留比例至少 0.10，目标占用率须小于 1 减预留比例")

    @property
    def limit(self):
        return 1 - self.reserve

    def room(self, snapshot: Memory, ratio: float):
        # Keep 2 GiB on desktops, scale the floor down on small machines.
        return snapshot.remaining(ratio, min(2 * GiB, snapshot.total // 5))

    def fits(self, snapshot: Memory, amount: int):
        ram, commit = self.room(snapshot, self.limit)
        return ram >= amount and (commit is None or commit >= amount)


def worker_limit(days, requested):
    logical = os.cpu_count() or 1
    if days < 80:
        return 1
    if requested > 0:
        return min(requested, logical, math.ceil(days / 80))
    physical = psutil.cpu_count(logical=False) or logical
    return max(1, min(logical - 1, physical, math.ceil(days / 80)))


class Planner:
    def __init__(self, policy: Policy, cost: BatchCost, width, requested, available: Memory):
        self.policy = policy
        self.cost = cost
        self.requested = requested
        self.limit = worker_limit(cost.dates, requested)
        self.width = width
        while self.width > 1 and not self._single_fits(available, self.width):
            self.width = max(1, self.width // 2)
        self.worker = WorkerCost.initial(cost.scratch(self.width), bool(available.commit_limit))
        self.history = []
        self.ceiling = self.limit
        self.last_change = -2

    def _single_fits(self, snapshot, width):
        return self.policy.fits(snapshot, self.cost.fixed(width) + self.cost.scratch(width))

    def fresh(self, snapshot, width):
        """Capacity when no child process is resident. The parent is already accounted for."""
        if not self._single_fits(snapshot, width):
            raise MemoryError("剩余内存或提交额度不足以保留安全余量，请缩小 --batch-size 或释放内存")
        ratio = self.policy.limit if self.requested > 0 else self.policy.target
        slots = self._slots(snapshot, ratio, self.cost.fixed(width))
        return max(1, min(self.ceiling, slots))

    def _slots(self, snapshot, ratio, fixed=0):
        ram, commit = self.policy.room(snapshot, ratio)
        slots = (ram - fixed) // self.worker.physical
        if commit is not None:
            slots = min(slots, (commit - fixed) // self.worker.commit)
        return slots

    def after_load(self, snapshot, width, workers, resident):
        """Recheck after potentially slow I/O, excluding the already resident input cube."""
        outputs = self.cost.output(width)
        scratch = self.cost.scratch(width)
        if not self.policy.fits(snapshot, outputs + scratch):
            return 0
        if resident:
            return workers if self.policy.fits(snapshot, outputs + workers * scratch) else 0
        slots = self._slots(snapshot, self.policy.limit, outputs)
        return min(workers, max(1, slots))

    def after(self, monitor, workers, width, remaining):
        row = monitor.report(workers, self.cost.dates, width)
        self.history.append(row)
        if workers > 1:
            self.worker = self.worker.calibrated(monitor, self.cost.scratch(self.width))
        row["worker_budget_bytes"] = self.worker.physical
        row["worker_commit_budget_bytes"] = self.worker.commit
        if remaining == 0:
            return workers

        # The observed low point ALREADY includes live workers and batch buffers.
        # Only budget a delta here. Recheck actual free memory after closing a pool.
        slots = self._slots(monitor.low, self.policy.target)
        high = self.policy.limit - min(.02, (self.policy.limit - self.policy.target) / 2)
        if self._slots(monitor.low, high) < 0:
            self.last_change = len(self.history)
            # A short external spike may have ended. Keep existing concurrency
            # only if the next full batch fits at target, and never grow on a spike.
            if monitor.latest is not None:
                extra = self.cost.fixed(self.width) + workers * self.cost.scratch(self.width)
                if monitor.serial_fallback:
                    extra += workers * self.worker.physical
                if self._slots(monitor.latest, self.policy.target, extra) >= 0:
                    return workers
            return max(1, workers + min(-1, slots))
        if self.requested > 0 or not self.policy.adaptive:
            return workers

        previous = self.history[-2] if len(self.history) > 1 else None
        if (previous and workers > previous["workers"] and width == previous["factors"]
                and row["factor_days_per_sec"] < previous["factor_days_per_sec"] * .95):
            self.ceiling = previous["workers"]
            return self.ceiling

        # Avoid spawn churn for short jobs, high CPU utilization and noisy measurements.
        if (slots <= 0 or monitor.samples < 3 or monitor.cpu >= 90 or
                row["seconds"] * remaining < 30 or len(self.history) - self.last_change < 2):
            return workers
        if workers == 1:
            # No worker pool to reuse. Both new children must fit.
            if slots < 2:
                return 1
            slots -= 1
        proposed = min(self.ceiling, workers + min(slots, 2))
        if proposed != workers:
            self.last_change = len(self.history)
        return proposed
