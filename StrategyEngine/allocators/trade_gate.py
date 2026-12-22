"""Rank buffers and forecasting gains from previously issued predictions."""
from collections import deque

import numpy as np

from RiskModel.specific import mature_labels
from .specific import expected_cost


def buffered_picks(scores, eligible, position, n, retain):
    candidates = np.flatnonzero(eligible)
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    band = order[:max(n, retain)]
    incumbents = band[position[band] > 0][:n]
    entrants = order[~np.isin(order, incumbents)]
    return np.concatenate([incumbents, entrants[:n-len(incumbents)]])


def slope(score, target):
    ok = np.isfinite(score) & np.isfinite(target)
    if ok.sum() < 40:
        return np.nan
    x = score[ok] - score[ok].mean()
    denom = x @ x
    return float(x @ target[ok] / denom) if denom > 1e-10 else np.nan


class EconomicGate:
    def __init__(self, horizon, rates, hurdle):
        self.horizon = horizon
        self.rates = rates
        self.hurdle = hurdle
        self.pending = deque()
        self.estimates = deque(maxlen=50)

    def accept(self, ctx, scores, target):
        t = ctx._t
        while self.pending and self.pending[0][0]+self.horizon+1 <= t:
            start, previous = self.pending.popleft()
            window = slice(start, start+self.horizon+2)
            realized = mature_labels(*(ctx._store.panel_for(k)[window] for k in
                                       ("specific_cc", "specific_day", "specific_night")),
                                     self.horizon)[0]
            beta = slope(previous, realized)
            if np.isfinite(beta):
                self.estimates.append(beta)
        self.pending.append((t, scores.copy()))
        # Warm up on issued forecasts. Never lock stale or ineligible holdings.
        if (len(self.estimates) < 3 or ctx.position.sum() < .5 or
                np.any((ctx.position > 0) & (~ctx.universe() | ~np.isfinite(scores)))):
            return True
        delta = target-ctx.position
        gain = float(delta @ np.nan_to_num(scores)) * max(0., np.mean(self.estimates))
        return gain > self.hurdle * expected_cost(delta, ctx.value, **self.rates)
