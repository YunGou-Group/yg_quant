"""Per-order costs, in currency units. Slippage is in the execution price."""
import numpy as np


def order_costs(notional, *, sell, commission, stamp, minimum):
    amount = np.abs(np.asarray(notional, dtype=np.float64))
    fees = np.where(amount > 1e-9, np.maximum(amount * commission, minimum), 0.0)
    tax = amount * stamp if sell else np.zeros_like(amount)
    return fees, tax
