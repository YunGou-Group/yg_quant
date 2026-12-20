"""Historical industry membership in effective-date order, without a dummy cube."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IndustryDay:
    ids: np.ndarray
    count: int
    reference: int

    def codes(self):
        """Map the day's reference to zero, preserving the other columns' order."""
        if self.count <= 1 or not np.any(self.ids >= 0):
            return None
        codes = self.ids.copy()
        codes[(self.ids >= 0) & (self.ids < self.reference)] += 1
        codes[self.ids == self.reference] = 0
        return codes

    def dummies(self, width):
        block = np.full((len(self.ids), width), np.nan)
        codes = self.codes()
        if codes is not None:
            for j in range(self.count):
                if j != self.reference:
                    block[:, j] = np.where(self.ids >= 0, self.ids == j, np.nan)
        return block


class IndustryHistory:
    """Only membership visible by the current trading day can select a reference."""

    def __init__(self, members, symbols):
        work = members.dropna(subset=["symbol", "industry_code"]).copy()
        work["start"] = pd.to_datetime(work["in_date"], errors="coerce").fillna(pd.Timestamp.min)
        work["stop"] = pd.to_datetime(work["out_date"], errors="coerce").fillna(pd.Timestamp.max)
        work = work.sort_values("start", kind="stable")
        self.size = len(symbols)
        self.columns = pd.Index(symbols).get_indexer(work["symbol"].astype(str))
        self.start = work["start"].to_numpy(dtype="datetime64[ns]")
        self.stop = work["stop"].to_numpy(dtype="datetime64[ns]")
        self.codes = work["industry_code"].astype(str).to_numpy()
        self.changes = np.unique(np.concatenate((self.start, self.stop)))
        self.epoch = -1
        self.ids = {}
        self.counts = np.zeros(0, dtype=np.int64)
        self.days = []

    def append(self, dates, mask):
        for dt, use in zip(pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]"), mask):
            epoch = self.changes.searchsorted(dt, side="right")
            if epoch != self.epoch:
                valid = (self.columns >= 0) & (self.start <= dt) & (dt < self.stop)
                self.row = np.full(self.size, None, dtype=object)
                self.row[self.columns[valid]] = self.codes[valid]
                self.epoch = epoch
            local, labels = pd.factorize(np.where(use, self.row, None), sort=False)
            ids = np.full(self.size, -1, dtype=np.int16)
            if len(labels):
                mapping = np.array([self.ids.setdefault(c, len(self.ids)) for c in labels], dtype=np.int16)
                ok = local >= 0
                ids[ok] = mapping[local[ok]]
                n = len(self.ids)
                if n > len(self.counts):
                    self.counts = np.pad(self.counts, (0, n - len(self.counts)))
                self.counts += np.bincount(ids[ok], minlength=n)
            ref = int(self.counts.argmax()) if self.ids else -1
            self.days.append(IndustryDay(ids, len(self.ids), ref))


class ExposureRows:
    """A style view with historical industry columns materialised only for requested days."""

    def __init__(self, style, industry):
        self.style = style
        self.days = industry.days if industry is not None else None
        self.width = len(industry.ids) if industry is not None else 0
        self.shape = (*style.shape[:2], style.shape[2] + self.width)

    def __getitem__(self, key):
        day, *rest = key if isinstance(key, tuple) else (key,)
        if isinstance(day, slice):
            rows = [self[i] for i in range(*day.indices(self.shape[0]))]
            arr = np.stack(rows) if rows else np.empty((0, *self.shape[1:]))
            return arr[(slice(None), *rest)]
        style = self.style[day]
        if self.width:
            index = day if day >= 0 else len(self.style) + day
            style = np.column_stack((style, self.days[index].dummies(self.width)))
        return style[tuple(rest)] if rest else style
