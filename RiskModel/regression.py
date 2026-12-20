"""One cross-section. Column zero is the intercept, industry ID 0 the reference."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fit:
    coefficients: np.ndarray
    count: int
    rank: int
    columns: int

    @property
    def valid(self):
        return self.rank == self.columns and np.isfinite(self.coefficients).all()


def grouped_sum(ids, values, groups):
    return np.column_stack([
        np.bincount(ids, weights=col, minlength=groups) for col in values.T
    ])


@dataclass(frozen=True)
class Design:
    x: np.ndarray
    ids: np.ndarray | None = None
    industries: int = 0  # number of non-reference categories

    @property
    def width(self):
        return self.x.shape[1] + self.industries

    def valid_rows(self):
        ok = np.isfinite(self.x).all(axis=1)
        if self.ids is not None:
            ok &= (self.ids >= 0) & (self.ids <= self.industries)
        return ok

    def take(self, rows):
        return Design(self.x[rows], None if self.ids is None else self.ids[rows], self.industries)

    def exposure(self, weights):
        """weights: stocks × portfolios. Only call on covered rows."""
        h = self.x.T @ weights
        if self.industries:
            h = np.vstack((h, grouped_sum(self.ids, weights, self.industries + 1)[1:]))
        return h

    def predict(self, coef):
        k = self.x.shape[1]
        value = self.x @ coef[:k]
        if self.industries:
            effects = np.zeros((self.industries + 1, *coef.shape[1:]))
            effects[1:] = coef[k:]
            value += effects[self.ids]
        return value

    def solve(self, target, min_obs, weights=None):
        """OLS/WLS on valid rows, with industry fixed effects partialled out.

        Inactive groups do not consume degrees of freedom. If group zero is
        absent, the first observed group becomes the local reference.
        """
        n = len(target)
        y = np.asarray(target, dtype=np.float64).reshape(n, -1) if n else None
        shape = (self.width, *target.shape[1:])
        k = self.x.shape[1]
        if self.ids is not None:
            size = np.bincount(self.ids, weights=weights, minlength=self.industries + 1)
            present = np.flatnonzero(size > 0)
            columns = k - 1 + len(present)
        else:
            columns = k
        if n < max(min_obs, columns + 5):
            return Fit(np.full(shape, np.nan), n, 0, columns)
        x = self.x
        if self.ids is not None:
            data = np.column_stack((x[:, 1:], y))
            weighted = data if weights is None else data * weights[:, None]
            means = grouped_sum(self.ids, weighted, len(size))
            means[present] /= size[present, None]
            data -= means[self.ids]
            x, y = data[:, :k - 1], data[:, k - 1:]
        if weights is not None:
            sw = np.sqrt(weights)[:, None]
            x, y = x * sw, y * sw
        coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if self.ids is not None:
            rank += len(present)
            offsets = means[:, k - 1:] - means[:, :k - 1] @ coef
            base = offsets[present[0]]
            offsets[size == 0] = base
            coef = np.vstack((base, coef, offsets[1:] - base))
        if rank < columns:
            coef.fill(np.nan)
        return Fit(coef.reshape(shape), n, int(rank), columns)
