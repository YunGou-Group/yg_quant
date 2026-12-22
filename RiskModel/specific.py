"""Realized residuals known at each close. No forward shifts in stored data."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .exposure import ExposureEngine, RAW_STYLE_NAMES, NLSIZE_NAME
from .style_returns import StyleReturnEngine

STYLES = (*RAW_STYLE_NAMES[:1], NLSIZE_NAME, *RAW_STYLE_NAMES[1:])


def residual(engine, design, weights, returns):
    fit = engine.fit_day(design, returns, weights)
    out = np.full(len(returns), np.nan)
    if fit.valid:
        ok = design.valid_rows() & np.isfinite(returns) & np.isfinite(weights) & (weights > 0)
        out[ok] = returns[ok] - design.take(ok).predict(fit.coefficients)
    return out


def realized_panels(raw, mask, industries, opens, closes):
    """Same prior-close design and cap WLS as portfolio attribution.

    Fit overnight separately so the exit open never depends on the exit close.
    Intraday is the remaining contribution rescaled to one unit of opening value.
    """
    model = ExposureEngine().build(raw, mask, industry_codes=industries, compact=True)
    if model.industry_ids is None:
        raise ValueError("缺少行业历史，无法估计行业中性特异收益")
    weights = model.weights.to_numpy()
    engine = StyleReturnEngine()
    cc, night, day = np.full((3, *opens.shape), np.nan)
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(invalid="ignore", divide="ignore"):
        for t, design in enumerate(model.designs(), 1):
            if t == len(opens):
                break
            prev = closes[t-1]
            ratio = np.where((prev > 0) & (opens[t] > 0), opens[t] / prev, np.nan)
            ret = np.where((prev > 0) & (closes[t] > 0), closes[t] / prev - 1, np.nan)
            cc[t] = residual(engine, design, weights[t-1], ret)
            night[t] = residual(engine, design, weights[t-1], ratio - 1)
            day[t] = (cc[t] - night[t]) / ratio
    # Industry labels used as categories only. Use first appearance for prefix stability.
    ids, _ = pd.factorize(industries.to_numpy().ravel(), sort=False)
    return dict(specific_cc=cc, specific_day=day, specific_night=night,
                risk_industry=ids.reshape(opens.shape).astype(float),
                **{"risk_" + name: model.panels[name].to_numpy() for name in STYLES})


def mature_labels(cc, day, night, horizon):
    """Row t earns entry intraday, intervening close returns and exit overnight.

    Inputs contain visible rows only. Missing legs invalidate the entire label.
    """
    if horizon < 1:
        raise ValueError("horizon 必须大于零")
    n = len(cc) - horizon - 1
    if n <= 0:
        return np.empty((0, cc.shape[1]))
    out = day[1:1+n] + night[1+horizon:]
    if horizon > 1:
        block = cc[2:-1]
        valid = np.isfinite(block)
        s = np.cumsum(np.where(valid, block, 0.), axis=0, dtype=float)
        count = np.cumsum(valid, axis=0, dtype=np.int32)
        h = horizon - 1
        out += s[h-1:]
        out[1:] -= s[:-h]
        complete = count[h-1:].copy()
        complete[1:] -= count[:-h]
        out[complete != h] = np.nan
    return out
