"""Incremental allocation costs after the shared panel store has been built."""
from dataclasses import dataclass

MiB = 1 << 20
GiB = 1 << 30


@dataclass(frozen=True)
class BatchCost:
    dates: int
    stocks: int
    keys: int
    read_width: int
    labels: bool
    rank_days: int
    source_stocks: int

    def cube(self, width):
        return self.dates * self.stocks * width * 4

    def loading(self, width):
        # Input panels, alignment scratch, raw packed payload and listing mask.
        return self.cube(min(width, self.read_width) + 1) + self.dates * self.source_stocks * 5

    def output(self, width):
        return self.dates * width * (self.keys * 4 + self.stocks * int(self.labels))

    def fixed(self, width):
        # Input frames are dropped before result/label arrays are allocated.
        return self.cube(width) + max(self.loading(width), self.output(width)) + 128 * MiB

    def scratch(self, width):
        rank_bytes = 4 if self.stocks <= 2**24 else 8
        ring = self.stocks * width * self.rank_days * rank_bytes
        # Per-day masks, ranks, regressions and metric temporaries.
        return ring + max(48 * MiB, self.stocks * width * 8 * 24)


@dataclass(frozen=True)
class WorkerCost:
    physical: int
    commit: int

    @classmethod
    def initial(cls, scratch, windows):
        # Cold start includes imports, JIT and native thread stacks. Replace with
        # observed private peaks after real work, without a separate dry run.
        physical = (704 if windows else 448) * MiB + scratch
        return cls(physical, 1728 * MiB + scratch if windows else physical)

    def calibrated(self, monitor, scratch):
        physical = self.physical
        commit = self.commit
        if monitor.worker_private:
            physical = max(256 * MiB + scratch, int(monitor.worker_private * 1.15))
        if monitor.worker_commit:
            commit = max(physical, int(monitor.worker_commit * 1.08))
        return WorkerCost(physical, commit)
