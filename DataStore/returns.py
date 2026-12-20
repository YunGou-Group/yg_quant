"""Research returns. A close-T feature can first trade at open T+1."""
import numpy as np

ENTRY_LAG = 1
FWD_RETURN_CLIP = (-0.999, 10.0)


def price_return(entry, exit_px, *, clip=True):
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(exit_px) & (exit_px > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(valid, exit_px / entry - 1.0, np.nan)
    if clip:
        np.clip(result, *FWD_RETURN_CLIP, out=result)
    return result


def training_window(ctx, lookback, horizon, *, refit=True):
    """Features end today. Row i of prices is entry for feature i.

    Only rows 0..lookback-1 have matured labels. The last exit is today's open.
    A cached predictor only consumes the current cross section.
    """
    if not refit:
        return 1, None
    need = int(lookback) + int(horizon) + ENTRY_LAG
    return need, ctx.history("open", need - ENTRY_LAG)
